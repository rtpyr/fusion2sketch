import json
import os
import tempfile
import unittest

from cad2sketch.core.engine import project_lines, to_palette_payload
from cad2sketch.core.opensketch_export import (rasterize, to_opensketch, to_svg, view_folder_name,
                                                write_npr_sketch)
from tests.test_reference_payload import SHEET, _bank, _box_lines


def _reference_payload():
    lines = project_lines(_box_lines(), (0.5, 0.5, 1.0), 60, 125, 1.4)
    return to_palette_payload(lines, 512, 512, concept_style='reference',
                              reference_bank=_bank(), reference_stylesheet=SHEET, stroke_seed=3)


class OpenSketchExportTest(unittest.TestCase):
    def test_reference_drawing_exports_in_opensketch_schema(self):
        payload = _reference_payload()
        sketch = to_opensketch(payload)
        self.assertEqual(set(sketch), {'canvas', 'strokes'})
        self.assertEqual(sketch['canvas'], {'height': 512, 'width': 512, 'pen_width': 1.5})
        self.assertEqual(len(sketch['strokes']), len(payload['lines']))
        last_t = -1.0
        for stroke, line in zip(sketch['strokes'], payload['lines']):
            self.assertEqual(set(stroke), {'is_removed', 'points'})
            self.assertIs(stroke['is_removed'], False)
            self.assertEqual(len(stroke['points']), len(line['stroke_points']))
            for point, value in zip(stroke['points'], line['opacity_profile']):
                self.assertEqual(set(point), {'x', 'y', 'p', 't'})
                self.assertAlmostEqual(point['p'], value, places=3)
                self.assertGreater(point['t'], last_t)
                last_t = point['t']
        json.dumps(sketch)

    def test_profile_resampled_over_arc_length(self):
        payload = {'width': 10, 'height': 10, 'lines': [
            {'stroke_points': [[0, 0], [1, 0], [3, 0], [4, 0]], 'opacity': 0.5,
             'opacity_profile': [0.0, 1.0]}]}
        p = [pt['p'] for pt in to_opensketch(payload)['strokes'][0]['points']]
        self.assertEqual(p, [0.0, 0.125, 0.375, 0.5])

    def test_written_to_reference_folder_layout(self):
        with tempfile.TemporaryDirectory() as root:
            path = write_npr_sketch(_reference_payload(), root, 'My:Part', 44.12, -126.08, 1.4)
            self.assertEqual(os.path.relpath(path, root),
                             os.path.join('My_Part', '44.12_-126.08_1.4', 'npr_sketch.json'))
            with open(path, encoding='utf-8') as stream:
                self.assertIn('strokes', json.load(stream))
            folder = os.path.dirname(path)
            with open(os.path.join(folder, 'npr_sketch.png'), 'rb') as stream:
                self.assertEqual(stream.read(8), b'\x89PNG\r\n\x1a\n')
            with open(os.path.join(folder, 'npr_sketch.svg'), encoding='utf-8') as stream:
                self.assertIn('<polyline', stream.read())
        self.assertEqual(view_folder_name(60, 125.0, 1.40), '60_125_1.4')


    def test_svg_and_raster_follow_pressure(self):
        sketch = {'canvas': {'width': 1000, 'height': 10, 'pen_width': 1.5}, 'strokes': [
            {'is_removed': False, 'points': [{'x': 2, 'y': 5.5, 'p': 0.8, 't': 0},
                                             {'x': 18, 'y': 5.5, 'p': 0.8, 't': 0.05}]},
            {'is_removed': True, 'points': [{'x': 2, 'y': 1, 'p': 1, 't': 0},
                                            {'x': 18, 'y': 1, 'p': 1, 't': 0.05}]}]}
        svg = to_svg(sketch)
        self.assertEqual(svg.count('<polyline'), 1)
        self.assertIn('stroke-opacity:0.8; stroke-width:0.8;', svg)
        _, _, rows = rasterize(sketch)
        self.assertLess(rows[5][10], 255 * 0.5)      # inked, ~ (1 - 0.8)
        self.assertEqual(rows[1][10], 255)           # removed stroke not drawn
        self.assertEqual(rows[9][10], 255)           # paper


if __name__ == '__main__':
    unittest.main()
