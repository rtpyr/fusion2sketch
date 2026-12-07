"""Measure stroke behaviour in OpenSketch concept sketches.

Offline research tool (needs numpy). It reads the CC0 OpenSketch
``sketches_json_first_viewpoint`` strokes together with the per-stroke
labels in ``sketches_labeling_first_viewpoint`` and writes a compressed
feature table used by ``fit_concept_style.py``.

The JSON reader is written from the published file layout; no pyLowStroke
code is used (pyLowStroke is licensed for internal non-commercial research).

Usage (run with ``python -I`` because the inputs are downloaded data):

    python -I tools/opensketch/extract_features.py <sketches_json_dir> <labeling_dir> <out.npz>
"""

import glob
import json
import os
import sys

import numpy as np

# OpenSketch label ids (svm_lines_classifier/data/lineTypesData.m) grouped
# into the line-hierarchy roles used by the concept renderer.
LABEL_GROUPS = {
    0: 'silhouette', 1: 'crease', 2: 'crease',
    3: 'hidden', 4: 'hidden',
    5: 'cross_section', 11: 'cross_section',
    6: 'axis',
    7: 'scaffold', 9: 'scaffold', 10: 'scaffold', 12: 'scaffold', 14: 'scaffold',
    8: 'vp_line', 15: 'vp_line',
    16: 'proportion', 17: 'proportion', 18: 'proportion', 19: 'proportion', 20: 'proportion',
}
GROUPS = ['silhouette', 'crease', 'hidden', 'cross_section', 'axis', 'scaffold', 'vp_line',
          'proportion']
N = 16  # samples per arc-length profile


def resample(points, values, count):
    """Resample xy points and per-point values uniformly over arc length."""
    seg = np.hypot(*np.diff(points, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-9:
        return None, None, 0.0
    u = np.linspace(0.0, s[-1], count)
    xy = np.stack([np.interp(u, s, points[:, 0]), np.interp(u, s, points[:, 1])], axis=1)
    vals = np.stack([np.interp(u, s, v) for v in values], axis=0) if values else None
    return xy, vals, float(s[-1])


def turning_laps(xy):
    """Total signed angle swept around the centroid, in full turns."""
    c = xy.mean(axis=0)
    a = np.unwrap(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))
    return abs(a[-1] - a[0]) / (2 * np.pi)


def lateral_profile(xy):
    """Signed perpendicular offset from the chord, normalised by chord length."""
    a, b = xy[0], xy[-1]
    chord = b - a
    length = np.hypot(*chord)
    if length <= 1e-9:
        return None
    n = np.array([-chord[1], chord[0]]) / length
    return (xy - a) @ n / length


def seg_intersections(p, q):
    """Return normalized arc-length parameters at crossings on both polylines."""
    a, b = p[:-1], p[1:]
    c, d = q[:-1], q[1:]
    r = (b - a)[:, None, :]
    s = (d - c)[None, :, :]
    denom = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    ca = c[None, :, :] - a[:, None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (ca[..., 0] * s[..., 1] - ca[..., 1] * s[..., 0]) / denom
        u = (ca[..., 0] * r[..., 1] - ca[..., 1] * r[..., 0]) / denom
    hit = (np.abs(denom) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    i, j = np.nonzero(hit)
    first = (i + t[hit]) / (len(p) - 1)
    second = (j + u[hit]) / (len(q) - 1)
    return first, second


def process_sketch(stroke_file, label_file, designer, obj):
    data = json.load(open(stroke_file))
    labels = json.load(open(label_file))['strokes_line_types']
    width = float(data['canvas']['width'])
    live = [s for s in data['strokes'] if not s['is_removed'] and len(s['points']) >= 2]
    if len(live) != len(labels):
        return []
    rows, dense = [], []
    t0 = None
    for order, (stroke, label) in enumerate(zip(live, labels)):
        pts = stroke['points']
        if isinstance(pts, dict):  # single-sample tap: labelled, but has no trajectory
            continue
        xy = np.array([[p['x'], p['y']] for p in pts], dtype=float)
        pr = np.array([p.get('p', 0.0) for p in pts], dtype=float)
        tt = np.array([p.get('t', 0.0) for p in pts], dtype=float)
        if t0 is None:
            t0 = tt[0]
        keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 1e-6])
        xy, pr, tt = xy[keep], pr[keep], tt[keep]
        if len(xy) < 3:
            continue
        rxy, rv, length = resample(xy, [pr, tt], N)
        rxy64, _, _ = resample(xy, [], 64)
        if rxy is None:
            continue
        duration = max(tt[-1] - tt[0], 1e-3)
        # Speed profile: arc-length increment over time increment per sample.
        ds = length / (N - 1)
        dt = np.maximum(np.diff(rv[1]), 1e-4)
        speed = np.concatenate([[ds / dt[0]], ds / dt]) / width
        chord = float(np.hypot(*(rxy[-1] - rxy[0])))
        closed = chord < 0.15 * length and length > 0.03 * width
        lat = lateral_profile(rxy64) if not closed else None
        if lat is not None:
            # Separate a smooth bow (low order fit) from hand tremor.
            x = np.linspace(0, 1, len(lat))
            coeff = np.polyfit(x, lat, 3)
            smooth = np.polyval(coeff, x)
            tremor = float(np.sqrt(np.mean((lat - smooth) ** 2)))
            bow = float(np.max(np.abs(smooth)))
            lat16 = np.interp(np.linspace(0, 1, N), x, lat)
        else:
            tremor = bow = np.nan
            lat16 = np.full(N, np.nan)
        rows.append(dict(
            designer=designer, obj=obj, label=int(label),
            group=LABEL_GROUPS.get(int(label), 'other'), order=order, n=len(labels),
            t_start=float(tt[0] - t0), duration=float(duration),
            length=length / width, chord=chord / width, closed=bool(closed),
            laps=float(turning_laps(rxy64)) if closed else 0.0,
            closure_gap=chord / max(length, 1e-9),
            p_mean=float(pr.mean()), p_max=float(pr.max()),
            bow=bow, tremor=tremor,
        ))
        dense.append((np.clip(rv[0], 0, 1), speed, lat16, rxy64 / width))
    # Overshoot past the last crossing near each end, and overlap repeats.
    shapes = [d[3] for d in dense]
    boxes = np.array([[s[:, 0].min(), s[:, 1].min(), s[:, 0].max(), s[:, 1].max()] for s in shapes])
    crossing_params = [[] for _ in rows]
    repeat_offsets = [[] for _ in rows]
    repeat_counts = np.zeros(len(rows), dtype=int)
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            # Axis-aligned bounds cheaply reject most stroke pairs before the
            # segment intersection and nearest-point calculations.
            boxes_overlap = not (
                boxes[i, 0] > boxes[j, 2] or boxes[j, 0] > boxes[i, 2] or
                boxes[i, 1] > boxes[j, 3] or boxes[j, 1] > boxes[i, 3])
            if boxes_overlap:
                first_t, second_t = seg_intersections(shapes[i], shapes[j])
                if first_t.size:
                    crossing_params[i].append(first_t)
                    crossing_params[j].append(second_t)

            # A pair's distance matrix supplies nearest distances in both
            # directions, so repeated-stroke matching only needs one matrix.
            if rows[i]['group'] != rows[j]['group']:
                continue
            if (boxes[j, 0] > boxes[i, 2] + .02 or boxes[j, 2] < boxes[i, 0] - .02 or
                    boxes[j, 1] > boxes[i, 3] + .02 or boxes[j, 3] < boxes[i, 1] - .02):
                continue
            delta = shapes[i][:, None, :] - shapes[j][None, :, :]
            distances = np.sqrt(np.einsum('ijk,ijk->ij', delta, delta))
            for index, nearest in ((i, distances.min(axis=1)), (j, distances.min(axis=0))):
                if float(np.mean(nearest < 0.012)) > 0.6:
                    repeat_counts[index] += 1
                    repeat_offsets[index].append(float(np.median(nearest)))

    for i, row in enumerate(rows):
        if row['closed']:
            row['overshoot_start'] = row['overshoot_end'] = np.nan
        else:
            ts = np.concatenate(crossing_params[i]) if crossing_params[i] else np.array([])
            head = ts[ts < 0.35]
            tail = ts[ts > 0.65]
            row['overshoot_start'] = float(head.min()) if head.size else np.nan
            row['overshoot_end'] = float(1 - tail.max()) if tail.size else np.nan
        row['repeats'] = int(repeat_counts[i])
        row['repeat_offset'] = (float(np.median(repeat_offsets[i]))
                                if repeat_offsets[i] else np.nan)
    return list(zip(rows, dense))


def main(json_dir, label_dir, out_path):
    items = []
    for label_file in sorted(glob.glob(os.path.join(label_dir, '*', '*',
                                                    'strokes_lines_types_view1_concept.json'))):
        designer, obj = label_file.split(os.sep)[-3:-1]
        stroke_file = os.path.join(json_dir, designer, obj, 'view1_concept.json')
        if os.path.exists(stroke_file):
            items.extend(process_sketch(stroke_file, label_file, designer, obj))
            print(designer, obj, len(items), flush=True)
    rows = [r for r, _ in items]
    keys = list(rows[0].keys())
    table = {k: np.array([r[k] for r in rows]) for k in keys}
    np.savez(out_path,
             pressure=np.array([d[0] for _, d in items]),
             speed=np.array([d[1] for _, d in items]),
             lateral=np.array([d[2] for _, d in items]),
             **{'row_' + k: v for k, v in table.items()})
    print('wrote', out_path, len(rows), 'strokes')


if __name__ == '__main__':
    main(*sys.argv[1:4])
