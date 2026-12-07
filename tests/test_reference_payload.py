import unittest

from cad2sketch.core.engine import project_lines, to_palette_payload
from cad2sketch.core.reference_style import ReferenceBank


def _box_lines():
    corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 2)]
    lines = []
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            if sum(1 for u, v in zip(a, b) if u != v) == 1:
                lines.append({'points': [a, b], 'kind': 'feature', 'operation': 'final-brep',
                              'visibility': 1.0})
    lines.append({'points': [(-0.5, 0, 0), (1.5, 0, 0)], 'kind': 'scaffold',
                  'operation': 'envelope', 'visibility': 1.0})
    return lines


def _bank():
    strokes = []
    for k in range(40):
        length = 20 + 15 * k
        strokes.append({'points': [[i * length / 9.0, 0.4 * ((i * 7 + k) % 3 - 1)] for i in range(10)],
                        'pressure': [0.7] * 10, 'smoothness': 0.001 * k})
    return ReferenceBank({'designer': 'Synthetic', 'strokes': strokes,
                          'opacity_profiles': [{'t': [0.0, 0.5, 1.0], 'o': [0.2, 0.8, 0.3]}]})


SHEET = {'opacities_per_type': {k: {'mu': 0.6, 'sigma': 0.5} for k in
                                ('scaffold', 'vis_edges', 'occ_edges', 'silhouette')},
         'overshooting_per_type': {'1': 0.08, '7': 0.14}}


class ReferencePayloadTest(unittest.TestCase):
    def test_reference_style_replaces_lines_with_bank_strokes(self):
        lines = project_lines(_box_lines(), (0.5, 0.5, 1.0), 60, 125, 1.4)
        payload = to_palette_payload(lines, 512, 512, concept_style='reference',
                                     reference_bank=_bank(), reference_stylesheet=SHEET, stroke_seed=3)
        self.assertEqual(payload['style_pipeline'], 'cad2sketch-reference')
        self.assertEqual(len(payload['lines']), len(lines))
        labels = {line['line_type'] for line in payload['lines']}
        self.assertEqual(labels, {'feature_line', 'grid_lines'})
        for stroke in payload['lines']:
            self.assertGreaterEqual(len(stroke['stroke_points']), 2)
            self.assertEqual(len(stroke['opacity_profile']), len(stroke['stroke_points']))
            self.assertTrue(all(0.0 <= v <= 1.0 for v in stroke['opacity_profile']))

    def test_reference_style_requires_bank(self):
        with self.assertRaises(ValueError):
            to_palette_payload([], concept_style='reference')


if __name__ == '__main__':
    unittest.main()
