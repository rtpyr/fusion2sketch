import unittest

from cad2sketch.core.reference_stylization import _apply_homography, _homography, _register, stylize_reference


class ReferenceStylizationTests(unittest.TestCase):
    def test_homography_reproduces_projective_sample_mapping(self):
        source = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                  (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5),
                  (0.25, 0.3), (0.7, 0.8)]
        target = [(2 * x + 0.1 * y + 4, 0.2 * x + 3 * y - 2) for x, y in source]
        fitted = _apply_homography(source, _homography(source, target))
        self.assertLess(max(((a[0]-b[0])**2 + (a[1]-b[1])**2)**0.5
                            for a, b in zip(fitted, target)), 1e-6)

    def test_line_registration_preserves_target_scale_and_location(self):
        target = [(100.0, 50.0), (200.0, 50.0)]
        exemplar = {'points': [(0.0, 0.0), (25.0, 0.2), (50.0, 0.0)]}
        result = _register(target, exemplar, 'line')
        self.assertIsNotNone(result)
        self.assertAlmostEqual(sum(p[1] for p in result) / len(result), 50.0, delta=1.0)
        self.assertAlmostEqual(result[-1][0] - result[0][0], 100.0, delta=1.0)

    def test_reference_mode_is_seeded_and_keeps_each_selected_line(self):
        lines = [{'points': [[0.1, 0.5], [0.9, 0.5]], 'kind': 'feature',
                  'feature_id': 1, 'sequence': 1, 'visibility': 0.9,
                  'reference_class': 'line'}]
        bank = [{'points': [[0.0, 0.0], [50.0, 0.3], [100.0, 0.0]],
                 'category': 'line', 'smoothness': 0.0}]
        stylesheet = {
            'overshooting_per_type': {'0': 0.0, '1': 0.0, '7': 0.0},
            'opacities_per_type': {
                'scaffold': {'mu': 0.2, 'sigma': 0.0},
                'silhouette': {'mu': 0.7, 'sigma': 0.0},
                'vis_edges': {'mu': 0.6, 'sigma': 0.0},
                'occ_edges': {'mu': 0.3, 'sigma': 0.0},
            },
        }
        profiles = [{'opacities': [[0.0, 0.2], [1.0, 0.6]]}]
        first = stylize_reference(lines, bank, stylesheet, profiles, seed=12)
        second = stylize_reference(lines, bank, stylesheet, profiles, seed=12)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]['line_type'], 'feature_line')
        self.assertTrue(all(value == first[0]['pressure'][0] for value in first[0]['pressure']))


if __name__ == '__main__':
    unittest.main()
