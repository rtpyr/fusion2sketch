"""Side-by-side concept-sketch comparison on one model and one camera.

Renders the same selected line set three ways:

1. current   - ``engine.to_palette_payload`` + the shipped ``ui/preview.html``
               renderer (procedural sine roughness, constant pressure);
2. procedural - ``concept_style`` rule-based OpenSketch-calibrated passes;
3. learned    - ``concept_style`` passes whose pressure/trajectory are
               sampled from the PCA+GMM model fitted on OpenSketch.

Line candidates are either loaded from a JSON file (``--lines``: a list of
line dicts with 3D ``points``/``kind``/``visibility``, e.g. captured from
Fusion) or built here for the repository's reference model
"CAD2Sketch Extrusion Hole" (20 x 16 x 6 cm prism, 2 cm radius through hole;
see tests/fusion/build_reference_models.py). The built-in model mirrors the
candidates that ``fusion/extract.py`` emits with the add-in defaults
(final-shape B-rep edges and cylinder silhouettes split into ray-visibility
runs, envelope scaffold, largest sketch-plane frame) and, with
``--construction rich``, the extra history candidates (envelope grid, hole
sketch frame, extrusion projection and profile lines). It is an emulation,
not a capture from Fusion.

Only the standard library is needed:

    python tools/concept_compare.py --out comparison.html [--construction rich]
"""

import argparse
import json
import os
import re
import sys
from math import cos, pi, sin

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from cad2sketch.core.concept_style import stylize_concept  # noqa: E402
from cad2sketch.core.engine import camera_basis, project_lines, select_lines, to_palette_payload  # noqa: E402
from cad2sketch.core.visibility import split_visibility_runs  # noqa: E402

W, D, H, R, CX, CY = 20.0, 16.0, 6.0, 2.0, 10.0, 8.0


def inside_solid(p, eps=1e-4):
    x, y, z = p
    in_box = eps < x < W - eps and eps < y < D - eps and eps < z < H - eps
    return in_box and (x - CX) ** 2 + (y - CY) ** 2 > (R + eps) ** 2


def occluded(point, eye, steps=600):
    for i in range(1, steps):
        t = i / float(steps)
        if t > 1 - 1e-3:
            break
        p = tuple(eye[k] + (point[k] - eye[k]) * t for k in range(3))
        if inside_solid(p):
            return True
    return False


def circle(z, n=48, start=0.0):
    return [(CX + R * cos(start + 2 * pi * i / n), CY + R * sin(start + 2 * pi * i / n), z)
            for i in range(n + 1)]


def segment(a, b, n=16):
    return [tuple(a[k] + (b[k] - a[k]) * i / n for k in range(3)) for i in range(n + 1)]


def build_lines(theta, phi, radius, construction):
    direction, _, _ = camera_basis(theta, phi)
    center = (W / 2, D / 2, H / 2)
    diagonal = (W * W + D * D + H * H) ** 0.5
    eye = tuple(center[i] + direction[i] * diagonal * radius for i in range(3))
    corners = [(0, 0, 0), (W, 0, 0), (W, D, 0), (0, D, 0), (0, 0, H), (W, 0, H), (W, D, H), (0, D, H)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    lines, sequence = [], 5000

    def add_runs(points, kind, priority, operation):
        nonlocal sequence
        flags = [occluded(p, eye) for p in points]
        for run, visibility in split_visibility_runs(points, flags):
            lines.append({'points': run, 'kind': kind, 'priority': priority, 'visibility': visibility,
                          'clutter': 0.0, 'sequence': sequence, 'operation': operation})
            sequence += 1

    dot = lambda a, b: sum(a[i] * b[i] for i in range(3))
    for a, b in edges:
        pa, pb = corners[a], corners[b]
        # Adjacent face normals of the box edge, as extract.py tests them.
        normals = []
        for axis in range(3):
            if pa[axis] == pb[axis]:
                value = pa[axis]
                hi = (W, D, H)[axis]
                n = [0, 0, 0]
                n[axis] = 1 if value == hi else -1
                normals.append(tuple(n))
        facing = [dot(n, direction) for n in normals[:2]]
        kind, priority = ('silhouette', 1.35) if facing[0] * facing[1] <= 0 else ('feature', 1.0)
        add_runs(segment(pa, pb), kind, priority, 'final-brep')
    add_runs(circle(H), 'feature', 1.0, 'final-brep')
    add_runs(circle(0.0), 'feature', 1.0, 'final-brep')
    # View-dependent silhouettes of the hole's cylinder.
    perp = (-direction[1], direction[0])
    norm = (perp[0] ** 2 + perp[1] ** 2) ** 0.5 or 1.0
    for sign in (-1, 1):
        x, y = CX + sign * R * perp[0] / norm, CY + sign * R * perp[1] / norm
        add_runs(segment((x, y, 0), (x, y, H)), 'silhouette', 1.4, 'final-brep-silhouette')
    # Envelope scaffold (always kept) and the base sketch-plane frame, which
    # is the largest frame and therefore retained by the final-only filter.
    for a, b in edges:
        lines.append({'points': [corners[a], corners[b]], 'kind': 'scaffold', 'priority': 0.12,
                      'visibility': 0.65, 'clutter': 0.0, 'sequence': -1, 'operation': 'envelope'})

    def frame(z, x0, x1, y0, y1, seq, group):
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        segs = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)),
                ((xm, y0), (xm, y1)), ((x0, ym), (x1, ym))]
        return [{'points': [(a[0], a[1], z), (b[0], b[1], z)], 'kind': 'scaffold', 'priority': 0.1,
                 'visibility': 0.7, 'clutter': 0.0, 'sequence': seq + 10 + i,
                 'operation': 'sketch-scaffold', 'scaffold_group': group,
                 'scaffold_role': 'plane-grid' if i >= 6 else 'plane-frame'} for i, (a, b) in enumerate(segs)]

    lines.extend(frame(0.0, 0, W, 0, D, 1000, 'sketch-plane:1000'))
    if construction == 'rich':
        lines.extend(frame(H, CX - R, CX + R, CY - R, CY + R, 3000, 'sketch-plane:3000'))
        lower, upper = (0, 0, 0), (W, D, H)
        for fixed in range(3):
            varying = [a for a in range(3) if a != fixed]
            for side in (0, 1):
                n = [0, 0, 0]
                n[fixed] = 1 if side else -1
                if dot(n, direction) <= 0:
                    continue
                value = upper[fixed] if side else lower[fixed]
                for frac in (1 / 3.0, 2 / 3.0):
                    for along, off in (varying, varying[::-1]):
                        s, e = list(lower), list(lower)
                        s[fixed] = e[fixed] = value
                        s[off] = e[off] = lower[off] + (upper[off] - lower[off]) * frac
                        s[along], e[along] = lower[along], upper[along]
                        lines.append({'points': [tuple(s), tuple(e)], 'kind': 'scaffold', 'priority': 0.06,
                                      'visibility': 0.45, 'clutter': 0.0, 'sequence': -1,
                                      'operation': 'envelope-grid'})
        for c in corners[:4]:
            lines.append({'points': [c, (c[0], c[1], H)], 'kind': 'projection', 'priority': 0.48,
                          'visibility': 0.72, 'clutter': 0.0, 'sequence': 2030, 'operation': 'extrude'})
        lines.append({'points': circle(H, 8), 'kind': 'profile', 'priority': 0.52, 'visibility': 0.75,
                      'clutter': 0.0, 'sequence': 4010, 'operation': 'extrude'})
        lines.append({'points': circle(0.0, 8), 'kind': 'section', 'priority': 0.38, 'visibility': 0.75,
                      'clutter': 0.0, 'sequence': 4020, 'operation': 'extrude'})
    return lines, center


def renderer_js():
    """The exact ``valueAt``/``drawLine`` functions shipped in ui/preview.html."""
    html = open(os.path.join(ROOT, 'ui', 'preview.html'), encoding='utf-8').read()
    start = html.index('function valueAt(')
    end = html.index('function render(')
    return html[start:end]


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Concept Sketch Comparison</title>
<style>
:root{--bg:#f4f2ee;--card:#fff;--ink:#1c1f24;--muted:#666}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#1b1c1f;--card:#26282c;--ink:#e8e6e1;--muted:#a3a3a3}}
:root[data-theme="dark"]{--bg:#1b1c1f;--card:#26282c;--ink:#e8e6e1;--muted:#a3a3a3}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif;padding:16px}
h1{font-size:18px;margin:0 0 4px}p{margin:0 0 12px;color:var(--muted);max-width:70em}
.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin-bottom:20px}
figure{margin:0;background:var(--card);border-radius:8px;padding:8px}
figcaption{font-weight:600;margin:4px 2px 6px}figcaption span{font-weight:400;color:var(--muted);display:block;font-size:12px}
canvas{width:100%;height:auto;background:#fff;border-radius:4px;display:block}
</style></head><body>
<h1>Concept sketch stylization: current vs OpenSketch-calibrated</h1>
<p>__INTRO__</p>
__ROWS__
<script>
const ctx0=document.createElement('canvas').getContext('2d');let ctx=ctx0;
__RENDERER__
const DATA=__DATA__;
for(const [id,payload] of Object.entries(DATA)){
  const canvas=document.getElementById(id);ctx=canvas.getContext('2d');
  ctx.fillStyle='#fff';ctx.fillRect(0,0,canvas.width,canvas.height);
  for(const line of payload.lines)drawLine(line,payload.roughness);
}
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', default='concept_comparison.html')
    parser.add_argument('--lines', help='JSON list of 3D line candidates (overrides the built-in model)')
    parser.add_argument('--construction', choices=('default', 'rich'), nargs='+',
                        default=['default', 'rich'])
    parser.add_argument('--theta', type=float, default=60.0)
    parser.add_argument('--phi', type=float, default=125.0)
    parser.add_argument('--radius', type=float, default=1.4)
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--payload-dir', help='also write the three payload JSON files here')
    args = parser.parse_args()

    data, rows = {}, []
    for scenario in args.construction:
        if args.lines:
            lines = json.load(open(args.lines))
            pts = [p for line in lines for p in line['points']]
            center = tuple((min(p[i] for p in pts) + max(p[i] for p in pts)) / 2 for i in range(3))
        else:
            lines, center = build_lines(args.theta, args.phi, args.radius, scenario)
        projected = project_lines(lines, center, args.theta, args.phi, args.radius)
        # Add-in defaults: clutter 10 %, construction balance 0.05, heuristic.
        # The rich scenario raises construction balance to 1.0 (a UI value),
        # otherwise the heuristic keeps no construction candidates at all.
        weight = 0.05 if scenario == 'default' else 1.0
        selected = select_lines(projected, 0.10, False, construction_weight=weight, solver='heuristic')
        variants = {
            'current': to_palette_payload(selected, args.size, args.size, roughness=0.6),
            'procedural': {'roughness': 0.0, 'lines': stylize_concept(
                selected, args.size, args.size, 'procedural', seed=args.seed)},
            'learned': {'roughness': 0.0, 'lines': stylize_concept(
                selected, args.size, args.size, 'learned', seed=args.seed)},
        }
        captions = {
            'current': ('1 · Current Fusion2Sketch', 'shipped preview renderer, constant pressure, sine roughness'),
            'procedural': ('2 · OpenSketch procedural', 'measured passes/overshoot/spread + per-role pressure, bow, tremor'),
            'learned': ('3 · OpenSketch learned (PCA+GMM)', 'same passes; pressure & trajectory sampled from fitted model'),
        }
        figures = []
        for name, payload in variants.items():
            key = '%s_%s' % (scenario, name)
            data[key] = payload
            title, sub = captions[name]
            figures.append('<figure><figcaption>%s<span>%s · %d strokes</span></figcaption>'
                           '<canvas id="%s" width="%d" height="%d"></canvas></figure>'
                           % (title, sub, len(payload['lines']), key, args.size, args.size))
            if args.payload_dir:
                os.makedirs(args.payload_dir, exist_ok=True)
                json.dump(payload, open(os.path.join(args.payload_dir, key + '.json'), 'w'))
        label = ('Add-in defaults (final shape only, construction balance 0.05)' if scenario == 'default'
                 else 'Construction-rich: final-only off (envelope grid, hole sketch frame, extrusion '
                      'projection/profile lines), construction balance 1.0')
        rows.append('<h2 style="font-size:15px;margin:8px 0">%s · %d selected lines</h2><div class="row">%s</div>'
                    % (label, len(selected), ''.join(figures)))
    intro = ('Same model (CAD2Sketch Extrusion Hole reference: 20&times;16&times;6 prism, r=2 through hole), '
             'same camera (theta %.0f&deg;, phi %.0f&deg;, distance %.1f diagonals), same line selection '
             '(heuristic, add-in defaults). Only stroke stylization differs. Geometry candidates are emulated '
             'from fusion/extract.py rules, not captured in Fusion.' % (args.theta, args.phi, args.radius))
    page = (PAGE.replace('__INTRO__', intro).replace('__ROWS__', ''.join(rows))
            .replace('__RENDERER__', renderer_js()).replace('__DATA__', json.dumps(data)))
    with open(args.out, 'w', encoding='utf-8') as handle:
        handle.write(page)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
