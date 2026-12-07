"""Validate cad2sketch.core.reference_style against released npr_sketch.svg.

For every extracted view the released inputs (``final_edges.json`` + reference
camera at the fitted 256 px display) are run through our port with several
seeds. Per-stroke statistics of ours and the released output are compared
with two-sample Kolmogorov-Smirnov distances. A side-by-side render is
written for visual inspection.

    python -I tools/eval/validate_reference.py <views_dir> <bank.json> <stylesheet.json> <out_dir> [seeds]
"""

import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from sketch_eval import (contact_sheet, fit_transform, load_edges, load_obj_vertices, parse_svg_polylines,  # noqa: E402
                         project_window, rasterize, reference_camera, view_angles, write_png)
from cad2sketch.core import reference_style as ref  # noqa: E402

DISPLAY = 256


def stroke_stats(strokes, clean, labels):
    rows = []
    for s in strokes:
        k = s.get('synthetic_index', None)
        idx = k if k is not None else s['_index']
        pts = [tuple(p) for p in s['points']]
        base = clean[idx]
        base_len = ref.polyline_length(base)
        if base_len <= 1e-9 or len(pts) < 2:
            continue
        curved = ref.is_curved(base)
        rows.append({'label': labels[idx], 'curved': curved,
                     'pressure': float(np.mean(s['pressure'])),
                     'length_ratio': ref.polyline_length(pts) / base_len,
                     'hausdorff_rel': ref.hausdorff(pts, base) / base_len,
                     'points': len(pts)})
    return rows


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, 'right') / len(a) - np.searchsorted(b, grid, 'right') / len(b))))


def summarize(rows, key, cond):
    vals = np.array([r[key] for r in rows if cond(r)])
    return vals


def main(views_dir, bank_path, sheet_path, out_dir, seeds=5):
    bank = ref.ReferenceBank.load(bank_path)
    sheet = json.load(open(sheet_path))
    released_rows, ours_rows, renders = [], [], []
    dropped, total, runtime = 0, 0, 0.0
    for edges_path in sorted(glob.glob(os.path.join(views_dir, '*', '*', 'final_edges.json'))):
        view_dir = os.path.dirname(edges_path)
        obj_dir = os.path.dirname(view_dir)
        edges = load_edges(edges_path)
        eye, center, up = reference_camera(load_obj_vertices(os.path.join(obj_dir, 'last_shape.obj')),
                                           *view_angles(os.path.basename(view_dir)))
        clean = [[tuple(p) for p in line] for line in
                 project_window([e['geometry_3d'] for e in edges], eye, center, up, DISPLAY)]
        labels = ref.style_labels(edges)
        released = parse_svg_polylines(os.path.join(view_dir, 'npr_sketch.svg'))
        for i, s in enumerate(released):
            s['_index'] = i
        released_rows += stroke_stats(released, clean, labels)
        ours_first = None
        for seed in range(seeds):
            start = time.time()
            result = ref.stylize(edges, clean, bank, sheet, seed=seed, display=DISPLAY)
            runtime += time.time() - start
            total += len(edges)
            dropped += len(edges) - len(result['strokes'])
            ours_rows += stroke_stats(result['strokes'], clean, labels)
            ours_first = ours_first or result['strokes']
        size = 360
        tf, scale = fit_transform([{'points': p} for p in clean], size)
        pen = ref.pen_width(DISPLAY) * scale
        renders += [rasterize(released, size, pen, transform=tf),
                    rasterize(ours_first, size, pen, transform=tf)]
    report = {'views': len(renders) // 2, 'seeds': seeds, 'dropped_strokes': dropped,
              'synthetic_strokes': total, 'seconds_per_view': runtime / max(1, len(renders) // 2 * seeds),
              'metrics': {}}
    groups = {
        'grid_lines': lambda r: r['label'] == 'grid_lines',
        'feature_line': lambda r: r['label'] == 'feature_line',
        'silhouette_line': lambda r: r['label'] == 'silhouette_line',
        'straight': lambda r: not r['curved'],
        'curved': lambda r: r['curved'],
    }
    for key in ('pressure', 'length_ratio', 'hausdorff_rel', 'points'):
        for name, cond in groups.items():
            a, b = summarize(released_rows, key, cond), summarize(ours_rows, key, cond)
            if len(a) == 0:
                continue
            report['metrics']['%s/%s' % (key, name)] = {
                'released_median': round(float(np.median(a)), 4), 'ours_median': round(float(np.median(b)), 4),
                'released_iqr': [round(float(v), 4) for v in np.percentile(a, [25, 75])],
                'ours_iqr': [round(float(v), 4) for v in np.percentile(b, [25, 75])],
                'n_released': int(len(a)), 'n_ours': int(len(b)), 'ks': round(ks(a, b), 3)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'reference_validation.json'), 'w') as stream:
        json.dump(report, stream, indent=1)
    write_png(os.path.join(out_dir, 'reference_validation_released_vs_ours.png'), contact_sheet(renders, 4))
    print(json.dumps({k: v for k, v in report.items() if k != 'metrics'}))
    for name, m in report['metrics'].items():
        print('%-28s released %8.3f %-18s ours %8.3f %-18s KS %.3f' % (
            name, m['released_median'], m['released_iqr'], m['ours_median'], m['ours_iqr'], m['ks']))


if __name__ == '__main__':
    main(*sys.argv[1:5], *(int(v) for v in sys.argv[5:6]))
