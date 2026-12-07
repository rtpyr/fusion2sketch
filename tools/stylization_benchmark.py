"""Render a same-geometry visual comparison: current fallback vs released reference.

Input is produced by ``tests/fusion/capture_quality_benchmark.py``. The capture
contains selected lines for several live Fusion models and fixed cameras.
Outputs stay outside Git by default in ``local_data/benchmark``.
"""

import argparse
import html
import json
import math
import os
import sys

from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from cad2sketch.core.engine import to_palette_payload  # noqa: E402
from cad2sketch.core.reference_stylization import stylize_reference  # noqa: E402


def _value_at(values, t, fallback=1.0):
    if not isinstance(values, (list, tuple)) or not values:
        return fallback
    x = max(0.0, min(1.0, t)) * (len(values) - 1)
    i = int(x)
    a = x - i
    return float(values[i]) * (1 - a) + float(values[min(i + 1, len(values) - 1)]) * a


def _draw_payload(payload, mode, out_path, seed):
    width, height = int(payload.get('width', 1000)), int(payload.get('height', 1000))
    base = Image.new('RGBA', (width, height), (255, 255, 255, 255))
    for line in payload.get('lines', ()):
        points = line.get('stroke_points') if mode == 'reference' else None
        points = points if points and len(points) > 1 else line.get('points', ())
        if len(points) < 2:
            continue
        lengths = [math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
                   for i in range(len(points) - 1)]
        total = sum(lengths) or 1.0
        dist = 0.0
        for i, (a, b) in enumerate(zip(points, points[1:])):
            seglen = lengths[i] or 1.0
            t = (dist + seglen * 0.5) / total
            if mode == 'reference':
                pressure = float((line.get('pressure') or [1.0])[-1])
                # Original OpenSketch raster rule: width and alpha scale by p.
                pen_width = max(0.2, float(line.get('width', 1.5)) * pressure)
                opacity = pressure
                path = [tuple(a), tuple(b)]
            else:
                pressure = _value_at(line.get('pressure'), t)
                opacity = float(line.get('opacity', 1.0)) * _value_at(line.get('opacity_profile'), t)
                pen_width = max(0.2, float(line.get('width', 1.0)) * pressure)
                path = []
                steps = max(2, int(math.ceil(seglen / 8.0)))
                nx, ny = -(b[1] - a[1]) / seglen, (b[0] - a[0]) / seglen
                for j in range(steps + 1):
                    u = j / steps
                    noise = (math.sin((line.get('id', 0) + 1) * 12.9898 + (i * steps + j) * 78.233) *
                             math.cos((line.get('id', 0) + 7) * 4.141 + u * 21.17) *
                             float(payload.get('roughness', 0.0)) * 1.3)
                    path.append((a[0] + (b[0] - a[0]) * u + nx * noise,
                                 a[1] + (b[1] - a[1]) * u + ny * noise))
            overlay = Image.new('RGBA', (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            color = (25, 29, 34, int(max(0.0, min(1.0, opacity)) * 255))
            draw.line(path, fill=color, width=max(1, int(round(pen_width))), joint='curve')
            radius = max(0.5, pen_width / 2.0)
            for x, y in (path[0], path[-1]):
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
            base = Image.alpha_composite(base, overlay)
            dist += seglen
    rgb = base.convert('RGB')
    rgb.save(out_path)
    return rgb


def _metrics(image, lines, reference=False):
    histogram = image.convert('L').histogram()
    ink = sum(histogram[:245])
    stats = {'stroke_count': len(lines), 'ink_coverage': ink / max(image.width * image.height, 1)}
    if reference:
        errors = [float(line['match_error']) for line in lines if line.get('match_error') is not None]
        relative_errors = []
        ratios = []
        by_class = {}
        for line in lines:
            target, drawn = line.get('points', ()), line.get('stroke_points', ())
            length = lambda pts: sum(math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(pts, pts[1:]))
            if len(target) > 1 and len(drawn) > 1:
                ratios.append(length(drawn) / max(length(target), 1e-9))
                if line.get('match_error') is not None:
                    relative_errors.append(float(line['match_error']) / max(length(target), 1e-9))
            label = line.get('line_type', 'unknown')
            by_class.setdefault(label, []).append(float((line.get('pressure') or [0])[0]))
        ratios.sort()
        errors.sort()
        relative_errors.sort()
        stats.update({
            'match_coverage': len(lines),
            'median_fit_error_px': errors[len(errors)//2] if errors else None,
            'p95_fit_error_px': errors[min(len(errors)-1, int(len(errors)*0.95))] if errors else None,
            'median_relative_fit_error': relative_errors[len(relative_errors)//2] if relative_errors else None,
            'p95_relative_fit_error': relative_errors[min(len(relative_errors)-1, int(len(relative_errors)*0.95))]
            if relative_errors else None,
            'median_drawn_to_target_length_ratio': ratios[len(ratios)//2] if ratios else None,
            'opacity_by_line_class': {key: sum(v)/len(v) for key, v in by_class.items()},
            'line_class_counts': {key: len(v) for key, v in by_class.items()},
        })
    return stats


def run(capture_path, bank_path, stylesheet_path, profiles_path, out_dir, seed):
    capture = json.load(open(capture_path, encoding='utf-8'))
    bank = json.load(open(bank_path, encoding='utf-8'))
    stylesheet = json.load(open(stylesheet_path, encoding='utf-8'))
    profiles = json.load(open(profiles_path, encoding='utf-8'))
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    html_rows = []
    for model in capture.get('models', ()):
        for view_index, view in enumerate(model.get('views', ())):
            lines = view['lines']
            token = '%s_view%02d' % (model['name'], view_index + 1)
            current = to_palette_payload(lines, 1000, 1000, roughness=0.6)
            reference = {'width': 1000, 'height': 1000, 'roughness': 0.0,
                         'lines': stylize_reference(lines, bank, stylesheet, profiles, 1000, 1000,
                                                    seed + view_index, scale_factor=1000.0 / 972.0)}
            current_image = _draw_payload(current, 'current', os.path.join(out_dir, token + '_current.png'), seed)
            reference_image = _draw_payload(reference, 'reference', os.path.join(out_dir, token + '_reference.png'), seed)
            matched = len(reference['lines'])
            row = {
                'model': model['name'], 'view': view_index + 1,
                'camera': view['camera'], 'candidate_count': view.get('candidate_count'),
                'selected_line_count': len(lines), 'reference_match_count': matched,
                'reference_match_rate': matched / max(len(lines), 1),
                'current': _metrics(current_image, current['lines']),
                'reference': _metrics(reference_image, reference['lines'], True),
                'images': {'current': token + '_current.png', 'reference': token + '_reference.png'},
                'construction_candidate_count': len(view.get('construction_candidates', ())),
                'construction_candidate_kinds': {
                    kind: sum(line.get('kind') == kind for line in view.get('construction_candidates', ()))
                    for kind in ('scaffold', 'profile', 'section', 'projection')},
            }
            rows.append(row)
            cam = view['camera']
            details = 'θ %.0f° · φ %.0f° · radius %.1f · selected %d · matched %d/%d' % (
                cam['theta'], cam['phi'], cam['radius'], len(lines), matched, len(lines))
            html_rows.append('<tr><th>%s<br><small>%s</small></th>'
                             '<td><img src="%s"></td><td><img src="%s"></td>'
                             '<td>%s</td></tr>' % (
                html.escape(model['name']), html.escape(details), row['images']['current'],
                row['images']['reference'], html.escape(json.dumps(row['reference'], sort_keys=True))))
    report = {'schema': 1, 'seed': seed, 'source_capture': os.path.abspath(capture_path),
              'bank_strokes': len(bank), 'rows': rows}
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    page = ('<!doctype html><meta charset="utf-8"><title>CAD2Sketch quality benchmark</title>'
            '<style>body{font:14px Segoe UI,Arial;margin:20px;color:#222}table{border-collapse:collapse;width:100%%}'
            'th,td{border:1px solid #ccc;padding:8px;vertical-align:top}th{text-align:left;width:170px}'
            'img{width:min(100%%,440px);height:auto;background:white}small{font-weight:normal;color:#666}'
            'caption{text-align:left;font-size:20px;font-weight:bold;padding:0 0 12px}'
            'pre{font-size:10px;white-space:pre-wrap}</style><table><caption>'
            'Fixed-view comparison · current Fusion2Sketch vs released CAD2Sketch stylization</caption>'
            '<thead><tr><th>Model and view</th><th>Current fallback</th><th>Reference mode</th><th>Measurements</th></tr></thead>'
            '<tbody>%s</tbody></table>' % ''.join(html_rows))
    with open(os.path.join(out_dir, 'comparison.html'), 'w', encoding='utf-8') as stream:
        stream.write(page)
    print(json.dumps({'rows': len(rows), 'bank_strokes': len(bank),
                      'comparison': os.path.join(out_dir, 'comparison.html'),
                      'metrics': os.path.join(out_dir, 'metrics.json')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--capture', default=os.path.join(ROOT, 'local_data', 'benchmark', 'fusion_line_sets.json'))
    parser.add_argument('--bank', required=True)
    parser.add_argument('--stylesheet', required=True)
    parser.add_argument('--profiles', required=True)
    parser.add_argument('--out', default=os.path.join(ROOT, 'local_data', 'benchmark', 'comparison'))
    parser.add_argument('--seed', type=int, default=20261207)
    args = parser.parse_args()
    run(args.capture, args.bank, args.stylesheet, args.profiles, args.out, args.seed)
