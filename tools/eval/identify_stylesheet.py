"""Score released npr_sketch.svg pressures under each designer stylesheet."""
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from sketch_eval import load_edges, parse_svg_polylines
from cad2sketch.core.reference_style import style_labels, is_curved

rows = []
for svg in sorted(glob.glob(os.path.join(sys.argv[1], '*', '*', 'npr_sketch.svg'))):
    edges = load_edges(os.path.join(os.path.dirname(svg), 'final_edges.json'))
    npr = parse_svg_polylines(svg)
    labels = style_labels(edges)
    const = all(max(s['pressure']) - min(s['pressure']) < 1e-9 for s in npr)
    print(svg.split(os.sep)[-3], 'edges', len(edges), 'npr strokes', len(npr), 'constant pressure per stroke:', const)
    if len(npr) != len(edges):
        continue
    for e, l, s in zip(edges, labels, npr):
        key = l if l != 'feature_line' else ('vis_edges' if float(e['visibility_score']) > 0.5 else 'occ_edges')
        rows.append((key, s['pressure'][0], is_curved([tuple(p) for p in s['points']])))
by = {}
for key, p, curved in rows:
    by.setdefault(key, []).append(p)
for k, v in by.items():
    print('released %-15s n=%3d mean=%.3f sd=%.3f' % (k, len(v), np.mean(v), np.std(v)))
table = {'grid_lines': 'scaffold', 'vis_edges': 'vis_edges', 'occ_edges': 'occ_edges', 'silhouette_line': 'silhouette'}
scores = []
for path in sorted(glob.glob(os.path.join(sys.argv[2], '*.json'))):
    sheet = json.load(open(path))['opacities_per_type']
    if not all(v in sheet for v in table.values()):
        print('skip (missing keys)', os.path.basename(path), sorted(sheet)); continue
    ll = 0.0
    for key, p, curved in rows:
        if curved:  # ellipses get opacity_multiplier
            continue
        st = sheet[table[key]]; mu, sd = st['mu'], max(st['sigma'] / 5, 1e-4)
        ll += -0.5 * ((p - mu) / sd) ** 2 - math.log(sd) if 0 < p < 1 else -1.0
    scores.append((ll, os.path.basename(path)))
for ll, name in sorted(scores, reverse=True)[:5]:
    print('loglik %9.1f  %s' % (ll, name))
