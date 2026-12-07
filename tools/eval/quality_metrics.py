"""Sketch-quality statistics comparable between real and generated sketches.

All metrics are scale-free (lengths relative to the sketch bounding-box
diagonal) so that real OpenSketch concept sketches (designer bank strokes,
grouped by ``sketch_index``) and generated sketches can be compared.

* ``pressure_cv``: mean within-stroke coefficient of variation of pressure
  (0 = mechanically constant stroke);
* ``taper``: mean pressure in the first/last 10% of arc length divided by the
  mean pressure in the middle 80% (1 = no fade-in/out);
* ``overdraw``: fraction of strokes whose samples lie mostly (>= 60%) within
  1% of the diagonal of another, similarly oriented stroke (repeated lines);
* ``rel_length``: stroke length / diagonal;
* ``curved_frac``: share of strokes with singular-value ratio > 0.05;
* ``opacity``: mean stroke pressure; ``opacity_spread``: its 90-10
  percentile spread (line-weight hierarchy);
* ``ink``: mean darkness of a 512 px render fitted to the sketch.
"""

import numpy as np


def _arclength(p):
    seg = np.hypot(*np.diff(p, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _resample(p, n=12):
    s = _arclength(p)
    if s[-1] <= 0:
        return np.repeat(p[:1], n, axis=0)
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])]


def _point_to_polyline(points, poly):
    a, b = poly[:-1], poly[1:]
    d = b - a
    l2 = np.maximum((d * d).sum(1), 1e-12)
    rel = points[:, None, :] - a[None]
    t = np.clip((rel * d[None]).sum(2) / l2[None], 0, 1)
    proj = a[None] + t[..., None] * d[None]
    return np.hypot(*(points[:, None, :] - proj).transpose(2, 0, 1)).min(1)


def stroke_arrays(strokes):
    out = []
    for s in strokes:
        p = np.asarray(s['points'], float)
        if len(p) >= 2 and _arclength(p)[-1] > 0:
            pr = np.asarray(s.get('pressure', [1.0] * len(p)), float)
            out.append((p, pr if len(pr) == len(p) else np.full(len(p), float(np.mean(pr)))))
    return out


def overdraw_rate(arrs, diag, tol=0.01, share=0.6):
    if len(arrs) < 2:
        return 0.0
    samples = [_resample(p) for p, _ in arrs]
    boxes = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p, _ in arrs])
    dirs = []
    for q in samples:
        v = q[-1] - q[0]
        n = np.hypot(*v)
        dirs.append(v / n if n > 0 else v)
    eps = tol * diag
    covered = 0
    for i, q in enumerate(samples):
        lo, hi = q.min(0) - eps, q.max(0) + eps
        cand = np.where((boxes[:, 0] <= hi[0]) & (boxes[:, 2] >= lo[0]) &
                        (boxes[:, 1] <= hi[1]) & (boxes[:, 3] >= lo[1]))[0]
        for j in cand:
            if j == i or abs(float(dirs[i] @ dirs[j])) < 0.9:
                continue
            if np.mean(_point_to_polyline(q, arrs[j][0]) <= eps) >= share:
                covered += 1
                break
    return covered / len(arrs)


def sketch_metrics(strokes, render=None):
    arrs = stroke_arrays(strokes)
    if not arrs:
        return {}
    allp = np.vstack([p for p, _ in arrs])
    diag = float(np.hypot(*(allp.max(0) - allp.min(0)))) or 1.0
    cv, taper, rel_len, curved, means = [], [], [], [], []
    for p, pr in arrs:
        s = _arclength(p)
        u = s / s[-1]
        mean = float(pr.mean())
        means.append(mean)
        cv.append(float(pr.std() / mean) if mean > 0 else 0.0)
        ends = pr[(u <= 0.1) | (u >= 0.9)]
        mid = pr[(u > 0.1) & (u < 0.9)]
        if len(ends) and len(mid) and mid.mean() > 0:
            taper.append(float(ends.mean() / mid.mean()))
        rel_len.append(s[-1] / diag)
        c = p - p.mean(0)
        sv = np.linalg.svd(c, compute_uv=False)
        curved.append(sv[0] > 0 and sv[1] / sv[0] > 0.05)
    out = {
        'strokes': len(arrs),
        'pressure_cv': float(np.mean(cv)),
        'taper': float(np.mean(taper)) if taper else 1.0,
        'overdraw': overdraw_rate(arrs, diag),
        'rel_length_median': float(np.median(rel_len)),
        'curved_frac': float(np.mean(curved)),
        'opacity': float(np.mean(means)),
        'opacity_spread': float(np.percentile(means, 90) - np.percentile(means, 10)),
    }
    if render is not None:
        out['ink'] = float(1.0 - render.mean())
    return out


def aggregate(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}
