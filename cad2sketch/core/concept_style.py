"""OpenSketch-calibrated concept-sketch stroke stylization.

This module only stylizes: it receives already projected and selected
lines (``engine.project_lines`` / ``engine.select_lines`` output, or any
line dicts with normalized ``points`` and a ``kind``) and turns every line
into one or more hand-drawn pen passes. Geometry extraction, the
intersection graph and the MILP/heuristic selection are untouched.

All parameters come from ``data/opensketch_concept_style.json``, fitted by
``tools/opensketch/fit_concept_style.py`` from the CC0 OpenSketch dataset
(Gryaditskaya et al., "OpenSketch: A Richly-Annotated Dataset of Product
Design Sketches", ACM TOG 38(6), 2019). Two stroke models are offered:

``procedural``
    Rule-based passes whose parameters are drawn from measured
    distributions: strokes per CAD edge, segment coverage, endpoint
    extension, inter-pass spread and angle (from strokes registered to the
    true projected 3D edges), per-role pressure level and taper, straight-
    stroke bow and tremor, ellipse laps.
``learned``
    Same pass structure, but each pass's pressure profile, trajectory
    deviation and pressure level are sampled jointly from a PCA + Gaussian
    mixture model conditioned on the stroke length.

Pressure drives both width and opacity linearly, as in the OpenSketch
recording interface (maximum width 1.5 px on its ~700 px canvases), so
darkness emerges from overlapping light passes rather than from a global
darkness setting. Only the Python standard library is used.
"""

import json
import os
import random
from math import atan2, cos, exp, hypot, log, pi, sin, sqrt

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'opensketch_concept_style.json')
DESCRIPTIVE = ('silhouette', 'crease', 'hidden', 'cross_section')
CONSTRUCTION_ORDER = ('axis', 'proportion', 'scaffold', 'vp_line', 'cross_section')
# Fusion line kinds -> OpenSketch line-hierarchy roles.
KIND_ROLES = {
    'silhouette': 'silhouette', 'feature': 'crease', 'scaffold': 'scaffold',
    'axis': 'axis', 'grid': 'axis', 'projection': 'vp_line', 'profile': 'cross_section',
    'section': 'cross_section', 'operation-profile': 'cross_section', 'midpoint': 'proportion',
}
# Construction passes per line. Not directly measurable from the registered
# edges (construction lines have no CAD counterpart); chosen from the
# per-stroke repeat statistics, which are about half those of descriptive lines.
CONSTRUCTION_PASSES = (0.0, 0.68, 0.26, 0.06)
OPENSKETCH_CANVAS = 691.0
TRUNCATION = 1.8
OPENSKETCH_MAX_WIDTH = 1.5

_STYLE_CACHE = {}


def load_style(path=DATA_PATH):
    if path not in _STYLE_CACHE:
        with open(path) as handle:
            _STYLE_CACHE[path] = json.load(handle)
    return _STYLE_CACHE[path]


# ---------------------------------------------------------------- sampling

def sample_quantiles(rng, quantiles, levels=(5, 10, 25, 50, 75, 90, 95)):
    """Inverse-CDF sample from stored percentiles (piecewise linear)."""
    if not quantiles:
        return 0.0
    u = rng.uniform(levels[0], levels[-1])
    for (l0, v0), (l1, v1) in zip(zip(levels, quantiles), zip(levels[1:], quantiles[1:])):
        if u <= l1:
            return v0 + (v1 - v0) * (u - l0) / float(l1 - l0)
    return quantiles[-1]


def sample_hist(rng, hist):
    total = float(sum(hist))
    pick, acc = rng.random() * total, 0.0
    for value, count in enumerate(hist):
        acc += count
        if pick <= acc and count:
            return value
    return len(hist) - 1


def _cholesky(m):
    n = len(m)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = m[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = sqrt(max(s, 1e-12)) if i == j else s / low[j][j]
    return low


class LearnedStrokeModel(object):
    """PCA + GMM over [pressure shape, lateral deviation, log length, pressure]."""

    def __init__(self, params):
        self.p = params
        self.dim = len(params['means'][0])
        self.len_index = self.dim - 2
        # Pre-compute per-component conditionals on the log-length coordinate.
        self.cond = []
        o = self.len_index
        rest = [i for i in range(self.dim) if i != o]
        for mean, cov in zip(params['means'], params['covariances']):
            s_oo = cov[o][o]
            s_ro = [cov[r][o] for r in rest]
            cond_cov = [[cov[r1][r2] - s_ro[a] * s_ro[b] / s_oo for b, r2 in enumerate(rest)]
                        for a, r1 in enumerate(rest)]
            self.cond.append((mean, s_oo, s_ro, _cholesky(cond_cov), rest))

    def sample(self, rng, length_fraction, tries=8):
        """Rejection-sample within the training set's 97th-percentile deviation."""
        limit = self.p.get('lateral_abs_p97')
        for _ in range(tries):
            result = self._sample_once(rng, length_fraction)
            if limit is None or max(abs(v) for v in result['lateral']) <= limit:
                return result
        scale = limit / max(max(abs(v) for v in result['lateral']), 1e-9)
        result['lateral'] = [v * scale for v in result['lateral']]
        return result

    def _sample_once(self, rng, length_fraction):
        p = self.p
        # Feature 32 is log(length / canvas width); condition the mixture on it.
        x_o = (log(max(length_fraction, 1e-4)) - p['feature_mean'][32]) / p['feature_std'][32]
        # Do not extrapolate the linear conditional beyond the training range
        # (very long CAD edges are rarer than designer strokes).
        x_o = max(-2.0, min(2.0, x_o))
        logw = []
        for w, (mean, s_oo, _, _, _) in zip(p['weights'], self.cond):
            d = x_o - mean[self.len_index]
            logw.append(log(max(w, 1e-12)) - 0.5 * (d * d / s_oo + log(s_oo)))
        mx = max(logw)
        probs = [exp(v - mx) for v in logw]
        pick, acc, j = rng.random() * sum(probs), 0.0, 0
        for j, pr in enumerate(probs):
            acc += pr
            if pick <= acc:
                break
        mean, s_oo, s_ro, chol, rest = self.cond[j]
        mu = [mean[r] + s_ro[a] * (x_o - mean[self.len_index]) / s_oo for a, r in enumerate(rest)]
        # Truncated latent noise ("truncation trick"): drops the mixture's
        # rare extreme samples, which are mostly mis-registered training
        # strokes, at the cost of slightly less variety.
        g = [max(-TRUNCATION, min(TRUNCATION, rng.gauss(0.0, 1.0))) for _ in rest]
        z = [mu[a] + sum(chol[a][b] * g[b] for b in range(a + 1)) for a in range(len(rest))]
        latent, pmean_std = z[:-1], z[-1]
        profile = [pm + sum(latent[k] * comp[i] for k, comp in enumerate(p['components']))
                   for i, pm in enumerate(p['profile_mean'])]
        fm, fs = p['feature_mean'], p['feature_std']
        values = [profile[i] * fs[i] + fm[i] for i in range(32)]
        pressure_mean = pmean_std * fs[33] + fm[33]
        return {'pressure_shape': values[:16], 'lateral': [v / 20.0 for v in values[16:32]],
                'pressure_mean': pressure_mean}


# ---------------------------------------------------------------- geometry

def _length(points):
    return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _cumulative(points):
    acc = [0.0]
    for a, b in zip(points, points[1:]):
        acc.append(acc[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    return acc


def _point_at(points, cum, s):
    """Point and unit tangent at arc length ``s`` (extrapolates linearly)."""
    total = cum[-1]
    if s <= 0 or s >= total:
        a, b = (points[0], points[1]) if s <= 0 else (points[-2], points[-1])
        d = max(hypot(b[0] - a[0], b[1] - a[1]), 1e-12)
        t = ((b[0] - a[0]) / d, (b[1] - a[1]) / d)
        base, off = (points[0], s) if s <= 0 else (points[-1], s - total)
        return (base[0] + t[0] * off, base[1] + t[1] * off), t
    lo, hi = 0, len(cum) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cum[mid] <= s:
            lo = mid
        else:
            hi = mid
    a, b = points[lo], points[hi]
    seg = max(cum[hi] - cum[lo], 1e-12)
    u = (s - cum[lo]) / seg
    return ((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u),
            ((b[0] - a[0]) / seg, (b[1] - a[1]) / seg))


def _smooth(values, t):
    """Catmull-Rom interpolation of evenly spaced samples at ``t`` in [0, 1]."""
    n = len(values)
    x = max(0.0, min(1.0, t)) * (n - 1)
    i = min(int(x), n - 2)
    u = x - i
    p0, p1, p2 = values[max(i - 1, 0)], values[i], values[i + 1]
    p3 = values[min(i + 2, n - 1)]
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                  + (3 * p1 - p0 - 3 * p2 + p3) * u * u * u)


def _interp(values, t):
    x = max(0.0, min(1.0, t)) * (len(values) - 1)
    i = int(x)
    if i >= len(values) - 1:
        return values[-1]
    return values[i] + (values[i + 1] - values[i]) * (x - i)


def _closed_spline(points, per_segment):
    n = len(points)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = points[i - 1], points[i], points[(i + 1) % n], points[(i + 2) % n]
        for k in range(per_segment):
            t = k / float(per_segment)
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t2
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t3) for j in (0, 1)))
    out.append(out[0])
    return out


def role_for(line):
    role = line.get('role') or KIND_ROLES.get(line.get('kind', 'feature'), 'scaffold')
    if role in ('crease', 'silhouette') and line.get('visibility', 1.0) < 0.5:
        role = 'hidden'
    return role


# ---------------------------------------------------------------- passes

class ConceptStylizer(object):
    def __init__(self, width, height, mode='procedural', seed=0, style=None, fidelity=1.0,
                 pen_scale=1.0):
        if mode not in ('procedural', 'learned'):
            raise ValueError("mode must be 'procedural' or 'learned'")
        self.style = style or load_style()
        self.width, self.height = float(width), float(height)
        self.mode, self.seed, self.fidelity = mode, seed, fidelity
        self.unit = max(width, height)
        # Pressure 1.0 -> OpenSketch maximum pen width, rescaled to this canvas.
        self.max_width = OPENSKETCH_MAX_WIDTH * self.unit / OPENSKETCH_CANVAS * pen_scale
        self.models = {}
        if mode == 'learned':
            for role, params in self.style['roles'].items():
                model = params.get('model') or self.style['roles']['scaffold']['model']
                self.models[role] = LearnedStrokeModel(model)

    def _pass_count(self, rng, role, length):
        if role in DESCRIPTIVE:
            count = max(1, sample_hist(rng, self.style['edges']['strokes_per_edge_hist']))
        else:
            count = max(1, sample_hist(rng, CONSTRUCTION_PASSES))
        if length < 0.03 * self.unit:
            count = min(count, 2)
        return count

    def _behaviour(self, rng, role, length, closed):
        """Pressure shape/level and lateral deviation profile for one pass."""
        params = self.style['roles'][role]
        if self.mode == 'learned' and not closed:
            sample = self.models[role].sample(rng, length / self.unit)
            shape = [max(0.0, v) for v in sample['pressure_shape']]
            peak = max(shape) or 1.0
            level = max(0.06, min(0.9, sample['pressure_mean'] * peak))
            return [v / peak for v in shape], level, [v * length for v in sample['lateral']]
        shape = params['pressure_shape']
        peak = max(shape)
        level = max(0.06, min(0.9, sample_quantiles(rng, params['pressure_mean']) / 0.85))
        # Bow of the stroke body with end hooks excluded, capped at the 90th
        # percentile.
        bow = (min(sample_quantiles(rng, params['bow_rel_straight']), params['bow_rel_straight'][5])
               * length * self.fidelity)
        tremor = sample_quantiles(rng, params['tremor_rel_straight']) * length * self.fidelity
        apex = rng.uniform(0.3, 0.7)
        sign = rng.choice((-1.0, 1.0))
        # Low-frequency waviness: random knots (ends pinned) interpolated
        # smoothly, rescaled to the sampled tremor RMS.
        knots = [0.0] + [rng.gauss(0.0, 1.0) for _ in range(rng.randint(3, 5))] + [0.0]
        wobble = [_smooth(knots, i / 15.0) for i in range(16)]
        rms = sqrt(sum(v * v for v in wobble) / 16.0) or 1.0
        lateral = []
        for i in range(16):
            t = i / 15.0
            # Single smooth bow peaking at ``apex``.
            arch = sin(pi * (t ** (log(0.5) / log(apex))))
            lateral.append(sign * bow * arch + tremor * wobble[i] / rms)
        return [v / peak for v in shape], level, lateral

    def _span(self, rng, role, first, length):
        """Covered fraction of the CAD edge and endpoint extensions (relative)."""
        edges = self.style['edges']
        if first:
            start, stop = 0.0, 1.0
        else:
            frac = sample_quantiles(rng, edges['segment_fraction'])
            if frac >= 0.95:
                start, stop = 0.0, 1.0
            else:
                frac = max(frac, 0.3)
                start = rng.uniform(0.0, 1.0 - frac)
                stop = start + frac
        if role in DESCRIPTIVE:
            # Measured beyond the registered CAD endpoint, in canvas units
            # (negative = stopping short). Clipped at the 90th percentile,
            # whose tail is mostly camera-registration error.
            q = edges['end_extension_canvas']
            ext = lambda: min(sample_quantiles(rng, q), q[5]) * self.unit * self.fidelity / length
        else:
            ext = lambda: sample_quantiles(rng, self.style['roles'][role]['overshoot_rel'])
        head = ext() if start == 0.0 else rng.uniform(-0.03, 0.0)
        tail = ext() if stop == 1.0 else rng.uniform(-0.03, 0.0)
        return start - head, stop + tail

    def stroke_passes(self, line, index):
        rng = random.Random((self.seed * 1000003) ^ (index * 7919 + 17))
        role = role_for(line)
        if role not in self.style['roles']:
            role = 'scaffold'
        pts = [(x * self.width, y * self.height) for x, y in line['points']]
        if len(pts) < 2:
            return []
        cum = _cumulative(pts)
        length = cum[-1]
        if length <= 1e-6:
            return []
        chord = hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        closed = chord < 0.05 * length and length > 0.02 * self.unit
        if closed and len(pts) < 40:
            # Coarsely sampled loops (e.g. 8-segment profile circles) are
            # interpolated with a closed Catmull-Rom spline through the
            # original samples, so the hand-drawn ellipse stays on them.
            pts = _closed_spline(pts[:-1] if chord < 1e-6 else pts, 12)
            cum = _cumulative(pts)
            length = cum[-1]
        edges = self.style['edges']
        passes = []
        # A loop's trajectory deviation scales with its diameter, not its
        # circumference (otherwise one bow folds the ellipse into a figure 8).
        scale_length = length / pi if closed else length
        for k in range(self._pass_count(rng, role, length)):
            shape, level, lateral = self._behaviour(rng, role, scale_length, closed)
            if k and role in DESCRIPTIVE:
                level = min(0.9, level * 1.08)  # re-traces were slightly firmer
            offset = (max(-2.0, min(2.0, rng.gauss(0.0, 1.0)))
                      * sample_quantiles(rng, edges['lateral_spread']) * self.unit)
            angle = (rng.choice((-1.0, 1.0)) * sample_quantiles(rng, edges['angle_error_deg'])
                     * pi / 180.0 * 0.5 * self.fidelity)
            if closed:
                points = self._ellipse_pass(rng, role, pts, cum, offset, lateral)
            else:
                s0, s1 = self._span(rng, role, k == 0, length)
                points = self._open_pass(pts, cum, s0 * length, s1 * length, offset, angle, lateral)
            count = len(points)
            pressure = [level * _interp(shape, i / max(count - 1, 1)) for i in range(count)]
            passes.append({'points': points, 'pressure': pressure, 'role': role, 'pass': k})
        return passes

    def _samples(self, length):
        return int(max(16, min(240, length / 3.0)))

    def _open_pass(self, pts, cum, s0, s1, offset, angle, lateral):
        span = max(s1 - s0, 1e-6)
        count = self._samples(span)
        base = [_point_at(pts, cum, s0 + span * i / (count - 1)) for i in range(count)]
        mid = base[count // 2][0]
        ca, sa = cos(angle), sin(angle)
        out = []
        for i, ((x, y), (tx, ty)) in enumerate(base):
            d = offset + _smooth(lateral, i / (count - 1.0))
            x, y = x - ty * d, y + tx * d
            dx, dy = x - mid[0], y - mid[1]
            out.append([round(mid[0] + ca * dx - sa * dy, 2), round(mid[1] + sa * dx + ca * dy, 2)])
        return out

    def _ellipse_pass(self, rng, role, pts, cum, offset, lateral):
        params = self.style['roles'][role]
        laps = min(1.6, max(0.92, sample_quantiles(rng, params['closed_laps'])))
        start = rng.random()
        total = cum[-1]
        count = self._samples(total * laps)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        mean_r = sum(hypot(p[0] - cx, p[1] - cy) for p in pts) / len(pts) or 1.0
        drift = sample_quantiles(rng, self.style['edges']['lateral_spread']) * self.unit * rng.choice((-1, 1))
        out = []
        for i in range(count):
            u = i / (count - 1.0)
            (x, y), _ = _point_at(pts, cum, ((start + laps * u) % 1.0) * total)
            # Offset and lap-to-lap drift (spiral closure) act as a scale about
            # the centre, so a flat perspective ellipse stays an ellipse; the
            # sampled trajectory deviation is added along the radius.
            scale = 1.0 + max(-0.12, min(0.12, (offset + drift * (u - 0.5) * 2) / mean_r))
            r = hypot(x - cx, y - cy) or 1.0
            px, py = cx + (x - cx) * scale, cy + (y - cy) * scale
            d = _smooth(lateral, u)
            out.append([round(px + (x - cx) / r * d, 2), round(py + (y - cy) / r * d, 2)])
        return out


def _order_key(item):
    role = item['role']
    if role in DESCRIPTIVE and role != 'cross_section':
        group = 2
    elif role == 'cross_section':
        group = 1
    else:
        group = 0
    return (group, item['sequence'], item['pass'])


def stylize_concept(lines, width=1024, height=1024, mode='procedural', seed=0, fidelity=1.0,
                    pen_scale=1.0, style=None):
    """Return palette-payload stroke dicts (one per pen pass) in drawing order.

    Context and scaffold lines come first, then cross-sections, then
    descriptive lines, matching the temporal ordering measured in OpenSketch.
    """
    stylizer = ConceptStylizer(width, height, mode, seed, style, fidelity, pen_scale)
    items = []
    for index, line in enumerate(lines):
        for p in stylizer.stroke_passes(line, index):
            p.update(source=index, sequence=line.get('sequence', index), line=line)
            items.append(p)
    items.sort(key=_order_key)
    result = []
    for order, item in enumerate(items):
        line = item['line']
        pressure = item['pressure']
        result.append({
            'id': order,
            'points': [[round(x * width, 2), round(y * height, 2)] for x, y in line['points']],
            'stroke_points': item['points'],
            # Width and opacity are both linear in pressure (OpenSketch interface).
            'width': stylizer.max_width,
            'opacity': 1.0,
            'pressure': [round(v, 4) for v in pressure],
            'opacity_profile': [round(v, 4) for v in pressure],
            'kind': line.get('kind', 'feature'),
            'line_type': item['role'],
            'role': item['role'],
            'pass': item['pass'],
            'source_line': item['source'],
            'feature_id': line.get('feature_id', line.get('sequence', item['source'])),
            'operation': line.get('operation'),
            'feature_name': line.get('feature_name', ''),
            'model_points': [[float(v) for v in p] for p in line.get('model_points', ())],
            'style': 'opensketch-' + mode,
            'designer': None, 'match_score': None, 'stroke_source': None,
        })
    return result
