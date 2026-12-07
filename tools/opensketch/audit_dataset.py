"""Audit the local OpenSketch dataset: what exists, how it lines up, what is learnable.

Offline research tool (numpy). Reads only the extracted CC0 OpenSketch folders
under ``os_root`` (``sketches_json_first_viewpoint``,
``sketches_json_second_viewpoint``, ``sketches_labeling_first_viewpoint``,
``sketches_svgs``, ``camera_parameters``, ``correspondanciesJSON``,
``objects``) and writes a JSON report. Nothing is downloaded or modified.

    python -I tools/opensketch/audit_dataset.py <os_root> <out.json>
"""

import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

LABEL_NAMES = {
    0: 'occluding_contour', 1: 'ridges_visible', 2: 'valleys_visible', 3: 'ridges_occluded',
    4: 'valleys_occluded', 5: 'cross_sections', 6: 'axis_and_grids', 7: 'scaffolds',
    8: 'scaffold_lines_to_vp', 9: 'scaffold_square', 10: 'scaffold_circle',
    11: 'surfacing_cross_section', 12: 'surfacing_cross_section_scaffold',
    13: 'surfacing_mirroring', 14: 'surfacing_temporary_plane', 15: 'surfacing_projection_lines',
    16: 'proportions_div_rect2', 17: 'proportions_div_rect3', 18: 'proportions_div_ellipse',
    19: 'proportions_mult_rect', 20: 'hinging_rotating', 21: 'ticks', 22: 'hatching', 23: 'text',
    24: 'outline', 25: 'shadow_construction', 26: 'background', 27: 'removed',
}


def sub(root, name):
    """Extracted zips nest one folder of the same name; accept either layout."""
    inner = os.path.join(root, name, name)
    return inner if os.path.isdir(inner) else os.path.join(root, name)


def q(values, qs=(5, 25, 50, 75, 95)):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    return {f'p{k}': round(float(np.percentile(a, k)), 4) for k in qs} | {'n': int(a.size)}


def points_of(stroke):
    pts = stroke.get('points', [])
    if isinstance(pts, dict):  # single tap stored as one object
        pts = [pts]
    return pts


def load_obj(path):
    verts, faces = [], []
    for line in open(path):
        if line.startswith('v '):
            verts.append([float(v) for v in line.split()[1:4]])
        elif line.startswith('f '):
            faces.append(len(line.split()) - 1)
    return np.array(verts), faces


def projector(model, width):
    m = np.array(model['mvMatrix'])
    fx = model.get('fx', model.get('f'))
    fy = model.get('fy', model.get('f'))
    skew = model.get('skew', 0.0)

    def project(points):
        c = np.c_[points, np.ones(len(points))] @ m
        xn, yn = c[:, 0] / -c[:, 2], c[:, 1] / -c[:, 2]
        x = fx * xn + skew * yn + model['u']
        y = fy * yn + model['v']
        return np.c_[width / 2 * x + width / 2, -width / 2 * y + width / 2]
    return project


def audit_sketch(path):
    data = json.load(open(path))
    strokes = data['strokes']
    width = float(data['canvas']['width'])
    live = [s for s in strokes if not s['is_removed']]
    n_pts, dts, pressures, durations, gaps, lengths = [], [], [], [], [], []
    nonmono = 0
    prev_end = None
    t_first = t_last = None
    for s in strokes:
        pts = points_of(s)
        t = np.array([p['t'] for p in pts], dtype=float)
        if t.size == 0:
            continue
        t_first = t[0] if t_first is None else min(t_first, t[0])
        t_last = t[-1] if t_last is None else max(t_last, t[-1])
    for s in live:
        pts = points_of(s)
        if not pts:
            continue
        t = np.array([p['t'] for p in pts], dtype=float)
        xy = np.array([[p['x'], p['y']] for p in pts], dtype=float)
        n_pts.append(len(pts))
        pressures.extend(p.get('p', np.nan) for p in pts)
        if len(t) > 1:
            d = np.diff(t)
            nonmono += int((d < 0).sum())
            dts.extend(d[d > 0])
            lengths.append(float(np.hypot(*np.diff(xy, axis=0).T).sum() / width))
        durations.append(t[-1] - t[0])
        if prev_end is not None:
            gaps.append(t[0] - prev_end)
        prev_end = t[-1]
    return {
        'width': width, 'pen_width': data['canvas'].get('pen_width'),
        'n_strokes': len(strokes), 'n_removed': len(strokes) - len(live), 'n_live': len(live),
        'n_live_single_point': sum(1 for s in live if len(points_of(s)) < 2),
        'n_points': int(sum(n_pts)), 'nonmonotonic_t': nonmono,
        'session_s': (t_last - t_first) if t_first is not None else None,
        '_dts': dts, '_pressures': pressures, '_durations': durations, '_gaps': gaps,
        '_lengths': lengths, '_npts': n_pts,
    }


def main(root, out_path):
    js1 = sub(root, 'sketches_json_first_viewpoint')
    js2 = sub(root, 'sketches_json_second_viewpoint')
    lab = sub(root, 'sketches_labeling_first_viewpoint')
    svg = sub(root, 'sketches_svgs')
    cam = sub(root, 'camera_parameters')
    cor = sub(root, 'correspondanciesJSON')
    objdir = sub(root, 'objects')

    meshes = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob(os.path.join(objdir, '**', '*.obj'), recursive=True)}
    designers = sorted(d for d in os.listdir(js1) if os.path.isdir(os.path.join(js1, d)))

    sketches, pooled = [], defaultdict(list)
    label_hist = Counter()
    label_by_designer = defaultdict(Counter)
    align = Counter()
    for view, base in (('view1', js1), ('view2', js2)):
        for path in sorted(glob.glob(os.path.join(base, '*', '*', f'{view}_*.json'))):
            designer, obj = path.split(os.sep)[-3:-1]
            mode = os.path.basename(path)[len(view) + 1:-5]
            if 'strokesStatistics' in path:
                continue
            rec = audit_sketch(path)
            for k in ('_dts', '_pressures', '_durations', '_gaps', '_lengths', '_npts'):
                pooled[(mode, k)].extend(rec.pop(k))
            rec.update(designer=designer, obj=obj, view=view, mode=mode,
                       has_png=os.path.exists(path[:-5] + '.png'),
                       has_svg=os.path.exists(os.path.join(
                           svg, f'{designer}_{obj}_{view}_{mode}.svg')),
                       has_camera=os.path.exists(os.path.join(
                           cam, f'{designer}_{obj}_{view}_camparam.json')),
                       has_correspondences=os.path.exists(os.path.join(
                           cor, f'{designer.lower()}_{obj}_v{view[-1]}_points.json')),
                       has_mesh=obj in meshes)
            lpath = os.path.join(lab, designer, obj, f'strokes_lines_types_{view}_{mode}.json')
            rec['has_labels'] = os.path.exists(lpath)
            if rec['has_labels']:
                labels = json.load(open(lpath))['strokes_line_types']
                rec['n_labels'] = len(labels)
                rule = ('live' if len(labels) == rec['n_live'] else
                        'all' if len(labels) == rec['n_strokes'] else 'mismatch')
                align[rule] += 1
                if mode == 'concept':
                    label_hist.update(labels)
                    label_by_designer[designer].update(labels)
            sketches.append(rec)

    # Camera check: reproject the 2D-3D correspondences with both camera models.
    residuals = {'restricted': [], 'general': []}
    for cpath in sorted(glob.glob(os.path.join(cor, '*_points.json'))):
        stem = os.path.basename(cpath)[:-len('_points.json')]
        who, rest = stem.split('_', 1)
        obj, v = rest.rsplit('_v', 1)
        designer = next((d for d in designers if d.lower() == who), None)
        campath = os.path.join(cam, f'{designer}_{obj}_view{v}_camparam.json')
        if designer is None or not os.path.exists(campath):
            continue
        c = json.load(open(cpath))
        camera = json.load(open(campath))
        p2 = np.array(c['points_2D_sketch'], dtype=float)
        p3 = np.array(c['points_3D_object'], dtype=float)
        for model in residuals:
            r = np.hypot(*(projector(camera[model], camera['width'])(p3) - p2).T)
            residuals[model].append(float(np.sqrt(np.mean(r ** 2)) / camera['width']))

    mesh_stats = {}
    for name, p in sorted(meshes.items()):
        v, f = load_obj(p)
        mesh_stats[name] = {'vertices': len(v), 'faces': len(f),
                            'face_sizes': dict(Counter(f)),
                            'bbox_min': v.min(0).round(4).tolist(),
                            'bbox_max': v.max(0).round(4).tolist()}

    def matrix(field):
        out = defaultdict(dict)
        for s in sketches:
            out[f"{s['view']}_{s['mode']}"][f"{s['designer']}/{s['obj']}"] = s[field]
        return out

    objects = sorted({s['obj'] for s in sketches})
    coverage = {}
    for key in ('view1_concept', 'view1_presentation', 'view2_concept', 'view2_presentation'):
        sel = [s for s in sketches if f"{s['view']}_{s['mode']}" == key]
        coverage[key] = {
            'sketches': len(sel),
            'designers': len({s['designer'] for s in sel}),
            'objects': len({s['obj'] for s in sel}),
            'with_labels': sum(s['has_labels'] for s in sel),
            'with_camera': sum(s['has_camera'] for s in sel),
            'with_correspondences': sum(s['has_correspondences'] for s in sel),
            'with_mesh': sum(s['has_mesh'] for s in sel),
            'with_labels_camera_mesh': sum(s['has_labels'] and s['has_camera'] and s['has_mesh']
                                           for s in sel),
            'strokes_total': sum(s['n_strokes'] for s in sel),
            'strokes_removed': sum(s['n_removed'] for s in sel),
            'points_total': sum(s['n_points'] for s in sel),
            'session_minutes': q([s['session_s'] / 60 for s in sel if s['session_s']]),
            'strokes_per_sketch': q([s['n_strokes'] for s in sel]),
        }
    designer_object = defaultdict(list)
    for s in sketches:
        if s['view'] == 'view1' and s['mode'] == 'concept':
            designer_object[s['designer']].append(s['obj'])

    report = {
        'root': os.path.abspath(root),
        'designers': designers,
        'objects': objects,
        'meshes_present': sorted(meshes),
        'objects_without_mesh': sorted(set(objects) - set(meshes)),
        'coverage': coverage,
        'designer_objects_view1_concept': {d: sorted(o) for d, o in designer_object.items()},
        'label_alignment_rule_counts': dict(align),
        'label_histogram_concept_view1': {
            f'{k}:{LABEL_NAMES.get(k, "?")}': v for k, v in sorted(label_hist.items())},
        'label_share_by_designer': {
            d: {LABEL_NAMES.get(k, str(k)): round(v / sum(c.values()), 4)
                for k, v in sorted(c.items())} for d, c in sorted(label_by_designer.items())},
        'sampling': {mode: {
            'dt_s': q(pooled[(mode, '_dts')]),
            'pressure': q(pooled[(mode, '_pressures')]),
            'stroke_duration_s': q(pooled[(mode, '_durations')]),
            'inter_stroke_gap_s': q(pooled[(mode, '_gaps')]),
            'stroke_length_canvas': q(pooled[(mode, '_lengths')]),
            'points_per_stroke': q(pooled[(mode, '_npts')]),
        } for mode in ('concept', 'presentation')},
        'camera_reprojection_rms_canvas': {k: q(v) for k, v in residuals.items()},
        'meshes': mesh_stats,
        'sketches': sketches,
    }
    with open(out_path, 'w') as f:
        json.dump(report, f, indent=1, default=float)
    print(json.dumps({k: report[k] for k in ('objects_without_mesh', 'coverage',
                                             'label_alignment_rule_counts',
                                             'camera_reprojection_rms_canvas')}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
