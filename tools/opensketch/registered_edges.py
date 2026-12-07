"""Relate designer strokes to the true projected CAD edges they depict.

Offline research tool (needs numpy). For every labelled first-view concept
sketch it projects the sharp straight edges of the OpenSketch reference
mesh with the sketch's estimated camera (``camera_parameters``; the
lower-error camera model against ``correspondanciesJSON`` is chosen), then
finds the descriptive strokes that trace each edge. It measures, per edge:
how many strokes cover it, how the edge is segmented, how far strokes
overshoot the true endpoints, angular error, and the lateral spread
between overlapping strokes. Lateral spread is measured around the strokes'
own mean, so it does not depend on the absolute camera error.

Usage (``-I`` because inputs are downloaded data):

    python -I tools/opensketch/registered_edges.py <os_root> <out.json>

``os_root`` contains the extracted ``sketches_json_first_viewpoint``,
``sketches_labeling_first_viewpoint``, ``camera_parameters``,
``correspondanciesJSON`` and ``objects`` folders.
"""

import glob
import json
import os
import sys

import numpy as np

DESCRIPTIVE = {0, 1, 2, 3, 4}


def find(root, *parts):
    hits = glob.glob(os.path.join(root, '**', *parts), recursive=True)
    return hits[0] if hits else None


def load_obj(path):
    verts, faces = [], []
    for line in open(path):
        if line.startswith('v '):
            verts.append([float(v) for v in line.split()[1:4]])
        elif line.startswith('f '):
            faces.append([int(tok.split('/')[0]) - 1 for tok in line.split()[1:]])
    return np.array(verts), faces


def sharp_chains(verts, faces, angle_deg=35.0, merge_deg=8.0):
    """Sharp/boundary mesh edges chained into straight 3D segments."""
    normals, edge_faces = [], {}
    for fi, f in enumerate(faces):
        a, b, c = verts[f[0]], verts[f[1]], verts[f[2]]
        n = np.cross(b - a, c - a)
        normals.append(n / max(np.linalg.norm(n), 1e-12))
        for i in range(len(f)):
            e = tuple(sorted((f[i], f[(i + 1) % len(f)])))
            edge_faces.setdefault(e, []).append(fi)
    cos_t = np.cos(np.radians(angle_deg))
    sharp = [e for e, fs in edge_faces.items()
             if len(fs) == 1 or (len(fs) == 2 and normals[fs[0]] @ normals[fs[1]] < cos_t)]
    adj = {}
    for a, b in sharp:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    used, chains = set(), []
    cos_m = np.cos(np.radians(merge_deg))

    def direction(a, b):
        d = verts[b] - verts[a]
        return d / max(np.linalg.norm(d), 1e-12)

    for a, b in sharp:
        if (a, b) in used:
            continue
        used.update({(a, b), (b, a)})
        chain = [a, b]
        for forward in (True, False):
            while True:
                end, prev = (chain[-1], chain[-2]) if forward else (chain[0], chain[1])
                nxt = [n for n in adj.get(end, ()) if (end, n) not in used and len(adj[end]) == 2
                       and direction(prev, end) @ direction(end, n) > cos_m]
                if not nxt:
                    break
                used.update({(end, nxt[0]), (nxt[0], end)})
                if forward:
                    chain.append(nxt[0])
                else:
                    chain.insert(0, nxt[0])
        p = verts[chain]
        length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
        if np.linalg.norm(p[-1] - p[0]) > 0.98 * length:
            chains.append((p[0], p[-1]))
    return chains


def projector(cam, width):
    def make(model):
        m = np.array(model['mvMatrix'])
        fx = model.get('fx', model.get('f'))
        fy = model.get('fy', model.get('f'))
        skew = model.get('skew', 0.0)

        def project(points):
            c = np.c_[points, np.ones(len(points))] @ m
            xn, yn = c[:, 0] / -c[:, 2], c[:, 1] / -c[:, 2]
            x = fx * xn + skew * yn + model['u']
            y = fy * yn + model['v']
            return np.c_[width / 2 * x + width / 2, -width / 2 * y + width / 2], -c[:, 2]
        return project
    return make(cam['restricted']), make(cam['general'])


def stroke_arrays(sketch_file):
    data = json.load(open(sketch_file))
    out = []
    for s in data['strokes']:
        if s['is_removed'] or len(s['points']) < 2:
            continue
        pts = s['points']
        if isinstance(pts, dict):
            out.append(None)
            continue
        out.append((np.array([[p['x'], p['y']] for p in pts]), np.array([p['p'] for p in pts]),
                    np.array([p['t'] for p in pts])))
    return out, float(data['canvas']['width'])


def stroke_vector(xy, pr, width, label, designer):
    """Pressure/trajectory behaviour of one stroke that traces a straight edge.

    The lateral profile is measured against the stroke's own chord, so it is
    independent of the camera registration error.
    """
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.linspace(0, s[-1], 64)
    pts = np.c_[np.interp(u, s, xy[:, 0]), np.interp(u, s, xy[:, 1])]
    chord = pts[-1] - pts[0]
    length = max(np.hypot(*chord), 1e-9)
    n = np.array([-chord[1], chord[0]]) / length
    lat = (pts - pts[0]) @ n / length
    x = np.linspace(0, 1, 64)
    smooth = np.polyval(np.polyfit(x, lat, 3), x)
    return dict(designer=designer, label=int(label), length=float(s[-1] / width),
                p_mean=float(pr.mean()),
                pressure=np.interp(np.linspace(0, s[-1], 16), s, pr).round(5).tolist(),
                lateral=np.interp(np.linspace(0, 1, 16), x, lat).round(6).tolist(),
                bow=float(np.abs(smooth).max()), tremor=float(np.sqrt(np.mean((lat - smooth) ** 2))))


def analyse(root):
    json_dir = os.path.dirname(os.path.dirname(os.path.dirname(
        find(root, 'Professional1', 'house', 'view1_concept.json'))))
    edges_out, strokes_out, seen = [], [], set()
    for label_file in sorted(glob.glob(os.path.join(root, '**', 'strokes_lines_types_view1_concept.json'),
                                       recursive=True)):
        designer, obj = label_file.split(os.sep)[-3:-1]
        cam_file = find(root, f'{designer}_{obj}_view1_camparam.json')
        corr_file = find(root, f'{designer.lower()}_{obj}_v1_points.json')
        obj_file = find(root, f'{obj}.obj')
        sketch_file = os.path.join(json_dir, designer, obj, 'view1_concept.json')
        if not all((cam_file, corr_file, obj_file, os.path.exists(sketch_file))):
            continue
        labels = json.load(open(label_file))['strokes_line_types']
        strokes, width = stroke_arrays(sketch_file)
        if len(strokes) != len(labels):
            continue
        cam = json.load(open(cam_file))
        corr = json.load(open(corr_file))
        p3, p2 = np.array(corr['points_3D_object']), np.array(corr['points_2D_sketch'])
        best = None
        for proj in projector(cam, width):
            err = np.sqrt(np.mean(np.sum((proj(p3)[0] - p2) ** 2, axis=1)))
            if best is None or err < best[0]:
                best = (err, proj)
        reg_err, project = best
        verts, faces = load_obj(obj_file)
        tol = 0.025 * width
        cand = [(i, s) for i, s in enumerate(strokes)
                if s is not None and labels[i] in DESCRIPTIVE and len(s[0]) >= 3]
        for a3, b3 in sharp_chains(verts, faces):
            (a, b), _ = project(np.array([a3, b3]))
            ab = b - a
            le = np.linalg.norm(ab)
            if le < 0.04 * width:
                continue
            u = ab / le
            n = np.array([-u[1], u[0]])
            matched = []
            for i, (xy, pr, tt) in cand:
                t = (xy - a) @ u / le
                d = (xy - a) @ n
                inside = (np.abs(d) < tol) & (t > -0.3) & (t < 1.3)
                if inside.mean() < 0.8:
                    continue
                sd = xy[-1] - xy[0]
                sl = np.linalg.norm(sd)
                if sl < 0.15 * le:
                    continue
                angle = np.degrees(np.arcsin(np.clip(abs(sd @ n) / sl, 0, 1)))
                if angle > 10:
                    continue
                if (designer, obj, i) not in seen:  # a stroke can lie on collinear edges
                    seen.add((designer, obj, i))
                    strokes_out.append(stroke_vector(xy, pr, width, labels[i], designer))
                matched.append(dict(index=i, t0=float(t.min()), t1=float(t.max()),
                                    offset=float(np.median(d)), angle=float(angle),
                                    p=float(pr.mean()), order=i / len(labels),
                                    length=float(sl / width), label=labels[i]))
            if not matched:
                edges_out.append(dict(designer=designer, obj=obj, edge_len=float(le / width),
                                      reg_err=float(reg_err / width), n=0))
                continue
            # Coverage of the true edge by the union of matched strokes.
            grid = np.linspace(0, 1, 101)
            covered = np.zeros_like(grid, dtype=int)
            for m in matched:
                covered += (grid >= m['t0']) & (grid <= m['t1'])
            offsets = np.array([m['offset'] for m in matched])
            # Strokes that reach the ends: how far beyond the (registered) endpoint.
            ends = [m['t1'] - 1 for m in matched if m['t1'] > 0.85] + \
                   [-m['t0'] for m in matched if m['t0'] < 0.15]
            edges_out.append(dict(
                designer=designer, obj=obj, edge_len=float(le / width), reg_err=float(reg_err / width),
                n=len(matched), coverage=float(np.mean(covered > 0)),
                depth_mean=float(covered[covered > 0].mean()) if covered.any() else 0.0,
                spread=float(np.std(offsets - offsets.mean()) / width) if len(matched) > 1 else 0.0,
                end_ext=[float(e * le / width) for e in ends],
                end_ext_rel=[float(e) for e in ends],
                seg_frac=[float(m['t1'] - m['t0']) for m in matched],
                angles=[m['angle'] for m in matched],
                first_stroke_p=float(matched[0]['p']),
                later_stroke_p=[m['p'] for m in matched[1:]],
            ))
        print(designer, obj, 'reg', round(reg_err / width, 4), 'edges', len(edges_out), flush=True)
    return edges_out, strokes_out


def summarise(edges):
    hit = [e for e in edges if e['n'] > 0]
    flat = lambda key: np.array([v for e in hit for v in e[key]])
    q = lambda a: [round(float(x), 4) for x in np.nanpercentile(a, [10, 25, 50, 75, 90])]
    n = np.array([e['n'] for e in hit])
    return {
        'edges_total': len(edges), 'edges_drawn': len(hit),
        'strokes_per_edge': {'mean': float(n.mean()), 'hist': np.bincount(np.minimum(n, 8)).tolist()},
        'coverage': q([e['coverage'] for e in hit]),
        'coverage_depth': q([e['depth_mean'] for e in hit]),
        'lateral_spread_canvas': q([e['spread'] for e in hit if e['n'] > 1]),
        'end_extension_canvas': q(flat('end_ext')),
        'end_extension_rel_edge': q(flat('end_ext_rel')),
        'segment_fraction': q(flat('seg_frac')),
        'angle_error_deg': q(flat('angles')),
        'first_vs_later_pressure': [float(np.mean([e['first_stroke_p'] for e in hit if e['later_stroke_p']])),
                                    float(np.mean(flat('later_stroke_p')))],
        'registration_error_canvas': q([e['reg_err'] for e in edges]),
    }


if __name__ == '__main__':
    edges, strokes = analyse(sys.argv[1])
    summary = summarise(edges)
    summary['straight_edge_strokes'] = len(strokes)
    summary['straight_edge_bow_rel'] = [round(float(v), 5) for v in
                                        np.percentile([s['bow'] for s in strokes], [10, 25, 50, 75, 90])]
    summary['straight_edge_tremor_rel'] = [round(float(v), 5) for v in
                                           np.percentile([s['tremor'] for s in strokes], [10, 25, 50, 75, 90])]
    json.dump({'summary': summary, 'edges': edges, 'strokes': strokes}, open(sys.argv[2], 'w'))
    print(json.dumps(summary, indent=1))
