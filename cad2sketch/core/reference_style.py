"""Released-code reproduction of CAD2Sketch stroke stylization.

This module is a research baseline. It ports, step by step and including
known quirks, what the official CAD2Sketch release runs for
``--npr_rendering`` (``single_url_processing.py`` 924-1060):

1. ``opacity_optimization.optimize_opacities`` (returns at line 85): a style
   label per line, then opacity ~ clip(N(mu, sigma/5), 0, 1) from the
   designer stylesheet.
2. ``line_rendering.geometry_match``: endpoint overshoot of straight lines by
   U(0, r*L) per end, r from ``overshooting_per_type``.
3. ``line_rendering.perturbate_sketch``: +-2% L endpoint jitter.
4. ``line_rendering.match_strokes`` with ``straight_line_nearest_neighbor_range
   =[0, 10]``, ``target_smoothness=0.3``, ``optimize_stroke_length=True``:
   length/smoothness candidate pool (100), 30 draws with replacement,
   class-specific registration (length scaling + Procrustes with a wiggle
   reject; homography; covariance ellipse map), discrete Hausdorff ranking,
   uniform choice among the best 10 (ellipses: 5), constant per-stroke
   opacity with opacity-profile point insertion.

Deviations that cannot be avoided without pyLowStroke/OpenCV are listed in
``REFERENCE_DEVIATIONS``. The module is dependency-free so it runs inside
Fusion's embedded Python. See
docs/research/2026-12-07-stylization-reference-comparison.md.
"""

import bisect
import json
import random
from math import acos, atan2, cos, hypot, isfinite, sin, sqrt

REFERENCE_DEVIATIONS = (
    'pyLowStroke eval_point(t) is assumed to be normalized arc-length interpolation.',
    'pyLowStroke is_curved() default threshold is not known; 0.05 is used '
    '(this value reproduces the cached library split exactly).',
    'pyLowStroke is_ellipse() for synthetic strokes is approximated (closed, curved polyline).',
    'cv2.findHomography(method=0) Levenberg-Marquardt refinement is omitted; '
    'normalized linear least squares is used.',
    'numpy RNG streams are replaced by a seeded Python RNG; outputs match statistically, not bitwise.',
    'np.argsort ties (quicksort) may order differently.',
)

# line_rendering.py: our labels -> OpenSketch categories
OVERSHOOT_MAPPING = {
    'extrude_line': 'scaffolds', 'fillet_line': 'scaffolds', 'feature_line': 'ridges visible',
    'grid_lines': 'scaffolds', 'sketch': 'scaffolds', 'outline': 'silhouette smooth',
    'section_lines': 'surfacing: cross section scaffold', 'silhouette_line': 'silhouette smooth',
    'circle_square_line': 'scaffolds',
}
OPENSKETCH_LABEL_IDS = {
    'silhouette smooth': 0, 'ridges visible': 1, 'vallleys visible': 2, 'ridges occluded': 3,
    'valleys occluded': 4, 'discriptive cross sections': 5, 'axis and grids': 6, 'scaffolds': 7,
    'scaffolds: lines to vp': 8, 'scaffolds: square for an ellipse': 9, 'scaffolds: tangents': 10,
    'surfacing: cross section': 11, 'surfacing: cross section scaffold': 12,
    'surfacing: mirroring': 13, 'surfacing: temporary plane': 14,
    'surfacing: projection lines': 15, 'proportions div. rectangle2': 16,
    'proportions div. rectangle3': 17, 'proportions div. ellipse': 18,
    'proportions mult. rectangle': 19, 'hinging and rotating elements': 20, 'ticks': 21,
    'hatching': 22, 'text': 23, 'outline': 24, 'shadow construction': 25, 'background': 26,
}
SMOOTHNESS_SENTINEL = 10000.0


# ---------------------------------------------------------------- randomness

class StyleRng:
    """Seeded (reproducible) or system-seeded (randomized) generator."""

    def __init__(self, seed=0, randomize=False):
        self.seed = None if randomize else int(seed)
        self._random = random.Random() if randomize else random.Random(self.seed)

    def uniform(self, low, high):
        return self._random.uniform(low, high)

    def normal(self, mu, sigma):
        return self._random.gauss(mu, sigma) if sigma > 0 else mu

    def choice(self, values):
        return values[self._random.randrange(len(values))]

    def choices(self, values, count):
        """``np.random.choice(values, count)``: with replacement."""
        return [values[self._random.randrange(len(values))] for _ in range(count)]

    def random(self):
        return self._random.random()


# ---------------------------------------------------------------- geometry

def polyline_length(points):
    return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def eval_point(points, t, total=None):
    """Point at normalized arc length ``t`` (shapely ``interpolate``)."""
    total = polyline_length(points) if total is None else total
    if total <= 0 or len(points) < 2:
        return tuple(points[0])
    target = max(0.0, min(1.0, t)) * total
    walked = 0.0
    for a, b in zip(points, points[1:]):
        seg = hypot(b[0] - a[0], b[1] - a[1])
        if walked + seg >= target and seg > 0:
            u = (target - walked) / seg
            return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
        walked += seg
    return tuple(points[-1])


def eval_points(points, count=10):
    """``eval_point`` at ``count`` evenly spaced ``t``; length computed once."""
    total = polyline_length(points)
    return [eval_point(points, t / float(count - 1), total) for t in range(count)]


def _mean(points):
    n = float(len(points))
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def principal_axes(points):
    """SVD of centred points: (singular values desc, axes as columns u)."""
    mx, my = _mean(points)
    sxx = sum((p[0] - mx) ** 2 for p in points)
    syy = sum((p[1] - my) ** 2 for p in points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    half_trace, det = (sxx + syy) / 2.0, sxx * syy - sxy * sxy
    disc = sqrt(max(half_trace * half_trace - det, 0.0))
    l1, l2 = half_trace + disc, max(half_trace - disc, 0.0)
    if abs(sxy) > 1e-15:
        v = (l1 - syy, sxy)
    else:
        v = (1.0, 0.0) if sxx >= syy else (0.0, 1.0)
    norm = hypot(*v) or 1.0
    v = (v[0] / norm, v[1] / norm)
    u = ((v[0], -v[1]), (v[1], v[0]))  # columns: major axis, minor axis
    return (sqrt(l1), sqrt(l2)), u


def sv_ratio(points):
    if len(points) < 2:
        return 0.0
    (s1, s2), _ = principal_axes(points)
    return s2 / s1 if s1 > 0 else 0.0


def is_curved(points, threshold=0.05):
    """pyLowStroke ``Stroke.is_curved``: minor/major singular value ratio."""
    return sv_ratio(points) > threshold


def is_ellipse_like(points, threshold=0.05, closure=0.1):
    """Approximation of pyLowStroke ``is_ellipse`` for synthetic strokes."""
    if len(points) <= 3 or not is_curved(points, threshold):
        return False
    gap = hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1])
    return gap <= closure * max(polyline_length(points), 1e-12)


def _point_segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d2 = dx * dx + dy * dy
    if d2 <= 0:
        return hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / d2))
    return hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _point_polyline_distance(p, line):
    if len(line) == 1:
        return hypot(p[0] - line[0][0], p[1] - line[0][1])
    return min(_point_segment_distance(p, a, b) for a, b in zip(line, line[1:]))


def _directed_vertex_distance(points, line):
    """max over ``points`` of ``_point_polyline_distance(p, line)``, inlined."""
    if len(line) == 1:
        lx, ly = line[0][0], line[0][1]
        return max(hypot(p[0] - lx, p[1] - ly) for p in points)
    segments = []
    for a, b in zip(line, line[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        segments.append((a[0], a[1], dx, dy, dx * dx + dy * dy))
    worst = None
    for p in points:
        px, py = p[0], p[1]
        best = None
        for ax, ay, dx, dy, d2 in segments:
            if d2 <= 0:
                dist = hypot(px - ax, py - ay)
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / d2))
                dist = hypot(px - ax - t * dx, py - ay - t * dy)
            if best is None or dist < best:
                best = dist
        if worst is None or best > worst:
            worst = best
    return worst


def hausdorff(first, second):
    """GEOS/shapely discrete Hausdorff: vertices to the other linestring."""
    if not first or not second:
        return float('inf')
    return max(_directed_vertex_distance(first, second), _directed_vertex_distance(second, first))


def project_normalized(points, p, total=None):
    """shapely ``LineString.project(Point, normalized=True)``."""
    total = polyline_length(points) if total is None else total
    if total <= 0:
        return 0.0
    best, best_along, walked = None, 0.0, 0.0
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = hypot(dx, dy)
        t = 0.0 if seg <= 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (seg * seg)))
        dist = hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)
        if best is None or dist < best:
            best, best_along = dist, walked + t * seg
        walked += seg
    return best_along / total


def np_interp(x, xp, fp):
    """``numpy.interp`` for scalar ``x`` (binary search, clamped)."""
    if x <= xp[0]:
        return fp[0]
    if x >= xp[-1]:
        return fp[-1]
    j = bisect.bisect_right(xp, x) - 1
    j = max(0, min(j, len(xp) - 2))
    span = xp[j + 1] - xp[j]
    if span == 0:
        return fp[j + 1]
    w = (x - xp[j]) / span
    return fp[j] + w * (fp[j + 1] - fp[j])


def rdp(points, epsilon):
    if len(points) < 3:
        return list(points)
    a, b = points[0], points[-1]
    index, dmax = 0, -1.0
    for i in range(1, len(points) - 1):
        d = _point_segment_distance(points[i], a, b) if a != b else hypot(points[i][0] - a[0], points[i][1] - a[1])
        if d > dmax:
            index, dmax = i, d
    if dmax > epsilon:
        left = rdp(points[:index + 1], epsilon)
        return left[:-1] + rdp(points[index:], epsilon)
    return [a, b]


def procrustes_2d(source, target):
    """trimesh ``procrustes(scale=False)`` (reflection allowed) on planar data.

    Returns ``(R, t)`` with ``target ~= R @ source + t``.
    """
    ms, mt = _mean(source), _mean(target)
    a00 = a01 = a10 = a11 = 0.0
    for p, q in zip(source, target):
        px, py, qx, qy = p[0] - ms[0], p[1] - ms[1], q[0] - mt[0], q[1] - mt[1]
        a00 += px * qx
        a01 += px * qy
        a10 += py * qx
        a11 += py * qy
    # maximise tr(R A), A = sum a b^T, over rotations and reflections
    rot_score = hypot(a00 + a11, a01 - a10)
    ref_score = hypot(a00 - a11, a01 + a10)
    if rot_score >= ref_score:
        theta = atan2(a01 - a10, a00 + a11)
        c, s = cos(theta), sin(theta)
        rot = ((c, -s), (s, c))
    else:
        theta = atan2(a01 + a10, a00 - a11)
        c, s = cos(theta), sin(theta)
        rot = ((c, s), (s, -c))
    tx = mt[0] - (rot[0][0] * ms[0] + rot[0][1] * ms[1])
    ty = mt[1] - (rot[1][0] * ms[0] + rot[1][1] * ms[1])
    return rot, (tx, ty)


def _solve_linear(matrix, rhs):
    n = len(rhs)
    m = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-14:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                f = m[r][col] / m[col][col]
                for k in range(col, n + 1):
                    m[r][k] -= f * m[col][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def _normalizer(points):
    mx, my = _mean(points)
    spread = sum(hypot(p[0] - mx, p[1] - my) for p in points) / len(points)
    s = sqrt(2.0) / spread if spread > 0 else 1.0
    return ((s, 0.0, -s * mx), (0.0, s, -s * my), (0.0, 0.0, 1.0))


def _apply_h(h, p):
    w = h[2][0] * p[0] + h[2][1] * p[1] + h[2][2]
    if abs(w) < 1e-15:
        return None
    return ((h[0][0] * p[0] + h[0][1] * p[1] + h[0][2]) / w,
            (h[1][0] * p[0] + h[1][1] * p[1] + h[1][2]) / w)


def _matmul3(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _inv_similarity(t):
    s = t[0][0]
    return ((1.0 / s, 0.0, -t[0][2] / s), (0.0, 1.0 / s, -t[1][2] / s), (0.0, 0.0, 1.0))


def find_homography(source, target):
    """Least-squares homography (cv2.findHomography method 0, linear part)."""
    if len(source) < 4:
        return None
    ns, nt = _normalizer(source), _normalizer(target)
    src = [_apply_h(ns, p) for p in source]
    dst = [_apply_h(nt, p) for p in target]
    ata = [[0.0] * 8 for _ in range(8)]
    atb = [0.0] * 8
    for (x, y), (u, v) in zip(src, dst):
        for row, rhs in (((x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y), u),
                         ((0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y), v)):
            for i in range(8):
                atb[i] += row[i] * rhs
                for j in range(8):
                    ata[i][j] += row[i] * row[j]
    h = _solve_linear(ata, atb)
    if h is None or not all(isfinite(v) for v in h):
        return None
    hn = ((h[0], h[1], h[2]), (h[3], h[4], h[5]), (h[6], h[7], 1.0))
    full = _matmul3(_inv_similarity(nt), _matmul3(hn, ns))
    if abs(full[2][2]) < 1e-15:
        return None
    return tuple(tuple(v / full[2][2] for v in row) for row in full)


# ---------------------------------------------------------------- bank

class ReferenceBank:
    """A converted designer stroke dataset with the reference preprocessing."""

    def __init__(self, data, curved_threshold=0.05):
        self.designer = data.get('designer')
        self.strokes = data['strokes']
        self.curved_threshold = curved_threshold
        profiles = data.get('opacity_profiles', [])
        self.profiles = profiles
        # median_opacities in match_strokes: max opacity if >1 sample, else -1
        self.profile_keys = [max(p['o']) if len(p['o']) > 1 else -1.0 for p in profiles]
        self.lengths = [polyline_length(s['points']) for s in self.strokes]
        self.straight_ids, self.curved_ids, self.ellipse_ids = [], [], []
        self._curved, self._ellipse = [], []
        for index, stroke in enumerate(self.strokes):
            points = stroke['points']
            curved = len(points) >= 2 and stroke.get('sv_ratio', sv_ratio(points)) > curved_threshold
            ellipse = bool(stroke.get('is_ellipse'))
            self._curved.append(curved)
            self._ellipse.append(ellipse)
            if len(points) < 2:
                continue  # is_curved() raises inside the reference try/except
            if not curved:
                self.straight_ids.append(index)
            elif not ellipse:
                self.curved_ids.append(index)
            if len(points) > 3 and ellipse:
                self.ellipse_ids.append(index)

    @classmethod
    def load(cls, path, **kwargs):
        with open(path, 'r', encoding='utf-8') as stream:
            return cls(json.load(stream), **kwargs)

    def is_curved(self, index):
        return self._curved[index]

    def is_ellipse(self, index):
        return self._ellipse[index]

    def raw_smoothness(self):
        values = []
        for index, stroke in enumerate(self.strokes):
            if stroke.get('smoothness') is None:
                raise AttributeError(
                    "stroke dataset has no 'smoothness' (the reference match_strokes "
                    "raises AttributeError for this designer)")
            values.append(float(stroke['smoothness']))
        for index in self.straight_ids:  # compute_smoothness_straight
            value = self.strokes[index].get('smoothness_straight')
            values[index] = float(value) if value is not None else values[index]
        return values


def _minmax(values):
    low = min(values)
    shifted = [v - low for v in values]
    high = max(shifted)
    return [v / high for v in shifted] if high > 0 else [float('nan')] * len(values)


def reference_smoothness_terms(bank, target_smoothness=0.3):
    """The double min-max normalisation of ``match_strokes`` (with its quirk)."""
    terms = _minmax(bank.raw_smoothness())
    terms = [abs(target_smoothness - v) for v in terms]
    return _minmax(terms)


def _argsort(values, ids=None):
    ids = list(range(len(values))) if ids is None else list(ids)
    return sorted(range(len(ids)), key=lambda k: values[ids[k]])


# ---------------------------------------------------------------- labels

def reference_style_label(edge, max_feature_id):
    """Label rule of ``geometry_match`` / ``optimize_opacities``."""
    labels = edge.get('original_labels') or [{'type': edge.get('type'), 'feature_id': edge.get('feature_id', 0)}]
    tmp_max = max(int(l.get('feature_id', 0)) for l in labels)
    types = [l.get('type') for l in labels]
    visibility = float(edge.get('visibility_score', edge.get('visibility', 1.0)))
    if tmp_max == max_feature_id and 'silhouette_line' in types and visibility > 0.9:
        return 'silhouette_line'
    if tmp_max == max_feature_id and ('feature_line' in types or edge.get('type') == 'feature_line'):
        return 'feature_line'
    return 'grid_lines'


def fusion_edge_record(line, final_feature_id):
    """Map a Fusion line dict to the reference edge fields used for labels."""
    kind = line.get('kind', 'feature')
    final = line.get('operation') in ('final-brep', 'final-brep-silhouette')
    feature_id = final_feature_id if final else int(line.get('feature_id', line.get('sequence', 0)) or 0)
    if kind == 'silhouette':
        line_type = 'silhouette_line'
    elif kind == 'feature':
        line_type = 'feature_line'
    else:
        line_type = 'grid_lines'
    return {'original_labels': [{'type': line_type, 'feature_id': feature_id}], 'type': line_type,
            'visibility_score': line.get('visibility', 1.0)}


def style_labels(edges):
    max_feature_id = max(max(int(l.get('feature_id', 0)) for l in
                             (e.get('original_labels') or [{'feature_id': e.get('feature_id', 0)}]))
                         for e in edges) if edges else 0
    return [reference_style_label(e, max_feature_id) for e in edges]


def sample_opacity(label, edge, stylesheet, rng):
    table = stylesheet['opacities_per_type']
    if label == 'grid_lines':
        stats = table['scaffold']
    elif label == 'feature_line':
        visibility = float(edge.get('visibility_score', edge.get('visibility', 1.0)))
        stats = table['vis_edges'] if visibility > 0.5 else table['occ_edges']
    else:
        stats = table['silhouette']
    return min(1.0, max(0.0, rng.normal(stats['mu'], stats['sigma'] / 5.0)))


def overshoot_ratio(label, stylesheet):
    key = str(OPENSKETCH_LABEL_IDS[OVERSHOOT_MAPPING[label]])
    return stylesheet.get('overshooting_per_type', {}).get(key, 0.1)


def overshoot_stroke(points, ratio, rng, curved_threshold=0.05):
    if is_curved(points, curved_threshold):
        return list(points)
    vx, vy = points[1][0] - points[0][0], points[1][1] - points[0][1]
    norm = hypot(vx, vy)
    if norm <= 0:
        return list(points)
    vx, vy = vx / norm, vy / norm
    length = polyline_length(points)
    a = rng.uniform(0.0, ratio * length)
    b = rng.uniform(0.0, ratio * length)
    p0, p1 = points[0], points[-1]
    return [(p0[0] - a * vx, p0[1] - a * vy), (p1[0] + b * vx, p1[1] + b * vy)]


def perturb_stroke(points, rng, amount=0.02, curved_threshold=0.05):
    if is_curved(points, curved_threshold):
        return list(points)
    length = polyline_length(points)
    jittered = [(p[0] + rng.uniform(-amount * length, amount * length),
                 p[1] + rng.uniform(-amount * length, amount * length)) for p in points]
    return jittered[:2]


# ---------------------------------------------------------------- registration

def match_straight(target, bank_points):
    """``match_two_strokes``: returns registered points or None (wiggle reject)."""
    t_len = polyline_length(target)
    if t_len <= 0 or polyline_length(bank_points) <= 0:
        return None
    other = eval_points(bank_points)
    s_pts = eval_points(target)
    simplified = rdp(other, t_len / 10.0)
    simplified_len = polyline_length(simplified)
    if simplified_len <= 0:
        return None
    scale = t_len / simplified_len
    other_mean, s_mean = _mean(other), _mean(target)
    scaled = [((p[0] - other_mean[0]) * scale, (p[1] - other_mean[1]) * scale) for p in other]
    ratio = polyline_length(scaled) / t_len
    if ratio < 0.9 or ratio > 1.1:
        return None
    scaled = [(p[0] + s_mean[0], p[1] + s_mean[1]) for p in scaled]
    rot, trans = procrustes_2d(scaled, s_pts)
    result = []
    for p in bank_points:
        x = scale * (p[0] - other_mean[0]) + s_mean[0]
        y = scale * (p[1] - other_mean[1]) + s_mean[1]
        result.append((rot[0][0] * x + rot[0][1] * y + trans[0], rot[1][0] * x + rot[1][1] * y + trans[1]))
    return result


def match_curve(target, bank_points):
    """``match_two_strokes_homography``."""
    other = eval_points(bank_points)
    s_pts = eval_points(target)
    h = find_homography(other, s_pts)
    if h is None:
        return None
    mapped = [_apply_h(h, p) for p in bank_points]
    return None if any(p is None for p in mapped) else mapped


def match_ellipse(target, bank_stroke):
    """``match_two_ellipses`` with the reference's exact matrix construction."""
    s1_points, s2_points = target, bank_stroke['points']
    s1_mean, s2_mean = _mean(s1_points), _mean(s2_points)
    (a1, b1), u1 = principal_axes(s1_points)
    u2, sv2 = bank_stroke.get('ellipse_u'), bank_stroke.get('ellipse_s')
    if not u2 or not sv2:
        sv2, u2 = principal_axes(s2_points)
    n2 = bank_stroke.get('ellipse_n', len(s2_points))
    if min(sv2) <= 0 or a1 <= 0:
        return None
    angle = acos(max(-1.0, min(1.0, u2[0][1])))
    s2_u_inv = ((-sin(-angle), cos(-angle)), (cos(-angle), -sin(-angle)))
    k2 = sqrt(n2 / 2.0)
    t2 = tuple(tuple(k2 * s2_u_inv[i][j] / sv2[i] for j in range(2)) for i in range(2))
    k1 = sqrt(2.0 / len(s1_points))
    t1 = tuple(tuple(k1 * u1[i][j] * (a1, b1)[j] for j in range(2)) for i in range(2))
    result = []
    for p in s2_points:
        x, y = p[0] - s2_mean[0], p[1] - s2_mean[1]
        x, y = t2[0][0] * x + t2[0][1] * y, t2[1][0] * x + t2[1][1] * y
        result.append((t1[0][0] * x + t1[0][1] * y + s1_mean[0], t1[1][0] * x + t1[1][1] * y + s1_mean[1]))
    return result


# ---------------------------------------------------------------- matching

def _vertex_arc_fractions(points):
    """``[project_normalized(points, v) for v in points]``, same result.

    Vertex ``i`` lies on segment ``i`` (``t = 0``, distance exactly 0), and
    ties keep the earliest segment, so segments after ``i`` never win and the
    scan stops there. Segment data is computed once per stroke.
    """
    total = polyline_length(points)
    if total <= 0:
        return [0.0] * len(points)
    segments, walked = [], 0.0
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = hypot(dx, dy)
        segments.append((a[0], a[1], dx, dy, seg, seg * seg, walked))
        walked += seg
    last = len(segments) - 1
    fractions = []
    for index, p in enumerate(points):
        px, py = p[0], p[1]
        best, best_along = None, 0.0
        for ax, ay, dx, dy, seg, seg2, before in segments[:min(index, last) + 1]:
            t = 0.0 if seg <= 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
            dist = hypot(px - ax - t * dx, py - ay - t * dy)
            if best is None or dist < best:
                best, best_along = dist, before + t * seg
                if dist == 0.0:
                    break
        fractions.append(best_along / total)
    return fractions


def _apply_opacity_profile(points, mean_opacity, bank):
    keys = bank.profile_keys
    if not keys:
        return list(points), [mean_opacity] * len(points)
    best = min(range(len(keys)), key=lambda i: abs(keys[i] - mean_opacity))
    profile_ts = bank.profiles[best]['t']
    coords_ts = _vertex_arc_fractions(points)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    inserted = [(np_interp(t, coords_ts, xs), np_interp(t, coords_ts, ys)) for t in profile_ts]
    merged = sorted(zip(coords_ts + list(profile_ts), list(points) + inserted), key=lambda item: item[0])
    coords = [p for _, p in merged]
    return coords, [mean_opacity] * len(coords)


def match_strokes(syn_strokes, bank, rng, scale_factor=1.0, target_smoothness=0.3,
                  neighbor_range=(0, 10), optimize_stroke_length=True, curved_threshold=0.05):
    """Port of ``line_rendering.match_strokes`` (released defaults).

    ``syn_strokes`` items: ``{'points': [...], 'pressure': p}``. Returns the
    matched strokes; strokes without any accepted candidate are dropped, as in
    the reference (``continue``).
    """
    smoothness = reference_smoothness_terms(bank, target_smoothness)
    straight, curved, ellipses = bank.straight_ids, bank.curved_ids, bank.ellipse_ids
    out = []
    for syn_index, syn in enumerate(syn_strokes):
        s_points = syn['points']
        s_len = polyline_length(s_points)
        if optimize_stroke_length:
            distance = _minmax([abs(s_len / scale_factor - length) for length in bank.lengths])
            similarity = [0.5 * a + 0.5 * b for a, b in zip(smoothness, distance)]
        else:
            similarity = smoothness
        order = _argsort(similarity, straight)[:100]
        close_ids = [straight[k] for k in rng.choices(order, 30)] if order else []
        s_curved = is_curved(s_points, curved_threshold)
        s_ellipse = syn.get('is_ellipse', is_ellipse_like(s_points, curved_threshold))
        if s_curved:
            order = _argsort(similarity, curved)[:100]
            close_ids = [curved[k] for k in rng.choices(order, 30)] if order else []
        if s_ellipse:
            close_ids = list(ellipses)
        kept, distances = [], []
        for other_id in close_ids:
            other_curved, other_ellipse = bank.is_curved(other_id), bank.is_ellipse(other_id)
            if s_curved != other_curved or (not s_ellipse and other_ellipse):
                continue
            other = bank.strokes[other_id]
            if len(other['points']) < 2:
                continue
            if not s_curved:
                new = match_straight(s_points, other['points'])
            elif not s_ellipse:
                new = match_curve(s_points, other['points'])
            else:
                new = match_ellipse(s_points, other)
            if new is None:
                continue
            distances.append(hausdorff(new, s_points))
            kept.append(other_id)
        if not kept:
            continue
        ranked = sorted(range(len(distances)), key=lambda k: distances[k])
        low, high = min(len(distances), neighbor_range[0]), neighbor_range[1]
        if s_curved:
            low, high = 0, (5 if s_ellipse else 10)
        window = ranked[low:high]
        chosen = kept[rng.choice(window)]
        other = bank.strokes[chosen]
        multiplier = 1.0
        if not s_curved:
            new = match_straight(s_points, other['points'])
        elif not s_ellipse:
            new = match_curve(s_points, other['points'])
        else:
            new = match_ellipse(s_points, other)
            multiplier = other.get('opacity_multiplier') or 1.0
        mean_opacity = multiplier * float(syn.get('pressure', 1.0))
        coords, pressure = _apply_opacity_profile(new, mean_opacity, bank)
        out.append({'points': coords, 'pressure': pressure, 'source_index': chosen,
                    'synthetic_index': syn_index, 'hausdorff': distances[kept.index(chosen)],
                    'candidates': len(kept), 'label': syn.get('label'),
                    'synthetic_points': list(s_points)})
    return out


def stylize(edges, projected, bank, stylesheet, seed=0, randomize=False, display=1000,
            clean=False, curved_threshold=0.05):
    """Full released ``--npr_rendering`` stroke pipeline.

    ``edges``: reference edge records (``original_labels``, ``type``,
    ``visibility_score``) aligned with ``projected`` 2D polylines in display
    pixels. Returns ``{'strokes': [...], 'labels': [...], 'seed': ...}``.
    """
    rng = StyleRng(seed, randomize)
    labels = style_labels(edges)
    opacities = [sample_opacity(label, edge, stylesheet, rng) for label, edge in zip(labels, edges)]
    syn = []
    for label, points in zip(labels, projected):
        points = [tuple(p[:2]) for p in points]
        if not clean:
            points = overshoot_stroke(points, overshoot_ratio(label, stylesheet), rng, curved_threshold)
        syn.append({'points': points, 'label': label})
    for item, opacity in zip(syn, opacities):
        item['pressure'] = opacity
    if clean:
        strokes = [dict(item, pressure=[1.0] * len(item['points'])) for item in syn]
        return {'strokes': strokes, 'labels': labels, 'seed': rng.seed}
    for item in syn:
        item['points'] = perturb_stroke(item['points'], rng, curved_threshold=curved_threshold)
    scale_factor = min(972.0, float(display)) / 972.0
    strokes = match_strokes(syn, bank, rng, scale_factor=scale_factor, curved_threshold=curved_threshold)
    time = 0.0
    for stroke in strokes:
        stroke['time'] = []
        for _ in stroke['points']:
            stroke['time'].append(round(time, 4))
            time += 0.05
        time += 0.05
    return {'strokes': strokes, 'labels': labels, 'seed': rng.seed, 'scale_factor': scale_factor}


def pen_width(display):
    """matplotlib ``lw = 1.5 * scale_factor`` points at dpi 100, in pixels."""
    return 1.5 * (min(972.0, float(display)) / 972.0) * 100.0 / 72.0
