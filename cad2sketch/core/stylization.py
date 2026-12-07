"""OpenSketch-style stroke matching and profile serialization.

Stroke assets are deliberately external. The matcher accepts a JSON bank
containing points and optional line-type, designer, pressure, opacity and
overshoot metadata.
"""

import json
import random
from math import atan2, cos, hypot, sin, sqrt


def resample_polyline(points, count=32):
    points = [tuple(point[:2]) for point in points or ()]
    if len(points) < 2:
        return points
    lengths = [hypot(points[i+1][0]-points[i][0], points[i+1][1]-points[i][1])
               for i in range(len(points)-1)]
    total = sum(lengths)
    if total <= 1e-12:
        return [tuple(points[0]) for _ in range(count)]
    result = []
    for sample in range(count):
        distance = total * sample / max(count-1, 1)
        traversed = 0.0
        for index, segment_length in enumerate(lengths):
            if distance <= traversed + segment_length or index == len(lengths)-1:
                t = max(0.0, min(1.0, (distance-traversed) / max(segment_length, 1e-12)))
                a, b = points[index], points[index+1]
                result.append((a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])))
                break
            traversed += segment_length
    return result


def _center(points):
    return (sum(p[0] for p in points)/len(points), sum(p[1] for p in points)/len(points))


def _icp(source, target, max_iterations=40, tolerance=1e-6):
    """Similarity ICP; return registered ordered stroke points and RMS distance."""
    src, dst = resample_polyline(source), resample_polyline(target)
    if len(src) < 2 or len(dst) < 2:
        raise ValueError('ICP matching requires two non-degenerate polylines')
    cs, ct = _center(src), _center(dst)
    src = [(p[0]-cs[0], p[1]-cs[1]) for p in src]
    dst = [(p[0]-ct[0], p[1]-ct[1]) for p in dst]
    source_radius = sqrt(sum(x*x+y*y for x, y in src) / len(src))
    target_radius = sqrt(sum(x*x+y*y for x, y in dst) / len(dst))
    if source_radius <= 1e-12 or target_radius <= 1e-12:
        raise ValueError('ICP matching requires non-zero stroke length')
    scale0 = target_radius / source_radius
    src = [(x*scale0, y*scale0) for x, y in src]
    previous_error = None
    for _ in range(max_iterations):
        pairs = [min(dst, key=lambda q: (p[0]-q[0])**2 + (p[1]-q[1])**2) for p in src]
        cs, cp = _center(src), _center(pairs)
        ax = ay = denominator = 0.0
        for p, q in zip(src, pairs):
            px, py, qx, qy = p[0]-cs[0], p[1]-cs[1], q[0]-cp[0], q[1]-cp[1]
            ax += px*qx + py*qy
            ay += px*qy - py*qx
            denominator += px*px + py*py
        angle = atan2(ay, ax)
        scale = hypot(ax, ay) / max(denominator, 1e-12)
        c, s = cos(angle), sin(angle)
        src = [(scale*(c*(x-cs[0])-s*(y-cs[1]))+cp[0],
                scale*(s*(x-cs[0])+c*(y-cs[1]))+cp[1]) for x, y in src]
        error = sum(min((p[0]-q[0])**2 + (p[1]-q[1])**2 for q in dst) for p in src) / len(src)
        if previous_error is not None and abs(previous_error-error) <= tolerance:
            break
        previous_error = error
    registered = [(x+ct[0], y+ct[1]) for x, y in src]
    return registered, sqrt(previous_error or 0.0)


def _affine_ellipse_registration(source, target):
    """Fit a closed/ellipse exemplar to target ellipse axes before ICP ranking."""
    src, dst = resample_polyline(source), resample_polyline(target)
    cs, ct = _center(src), _center(dst)

    def radii(points, center):
        return (sqrt(sum((p[0]-center[0])**2 for p in points) / len(points)),
                sqrt(sum((p[1]-center[1])**2 for p in points) / len(points)))

    sx, sy = radii(src, cs)
    tx, ty = radii(dst, ct)
    if min(sx, sy, tx, ty) <= 1e-12:
        return source
    # Ellipse strokes are commonly captured at different aspect ratios. An
    # axis fit provides the affine initialization; ICP handles rotation.
    return [(cs[0] + (p[0]-cs[0])*tx/sx,
             cs[1] + (p[1]-cs[1])*ty/sy) for p in source]


def _length(points):
    return sum(hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(points, points[1:]))


def _is_closed(points):
    return len(points) > 3 and hypot(points[0][0]-points[-1][0], points[0][1]-points[-1][1]) <= max(_length(points)*0.08, 1e-6)


def _curve_class(points, hint=None):
    hint = str(hint or '').lower()
    if 'ellipse' in hint or 'circle' in hint:
        return 'ellipse'
    if 'curve' in hint or 'arc' in hint or 'spline' in hint:
        return 'curve'
    if _is_closed(points):
        return 'ellipse'
    sampled = resample_polyline(points, 16)
    if len(sampled) < 3:
        return 'line'
    a, b = sampled[0], sampled[-1]
    chord = max(hypot(b[0]-a[0], b[1]-a[1]), 1e-12)
    deviation = max(abs((b[0]-a[0])*(a[1]-p[1]) - (a[0]-p[0])*(b[1]-a[1])) / chord
                    for p in sampled[1:-1])
    return 'line' if deviation <= chord * 0.025 else 'curve'


def _turn_signature(points, count=16):
    sampled = resample_polyline(points, count + 1)
    result = []
    for a, b, c in zip(sampled, sampled[1:], sampled[2:]):
        u, v = (b[0]-a[0], b[1]-a[1]), (c[0]-b[0], c[1]-b[1])
        result.append(atan2(u[0]*v[1]-u[1]*v[0], u[0]*v[0]+u[1]*v[1]))
    return result


def _symmetric_hausdorff(first, second):
    a, b = resample_polyline(first), resample_polyline(second)
    def directed(p, q):
        return max(min(hypot(x-r, y-s) for r, s in q) for x, y in p)
    return max(directed(a, b), directed(b, a))


def _profile(entry, key, fallback=None):
    value = entry.get(key, fallback)
    if isinstance(value, dict):
        for name in ('values', 'profile', 'opacities', 'pressures'):
            if name in value:
                return value[name]
    return value


def _metadata_matches(entry, line, shape_class):
    expected = entry.get('line_types', entry.get('kinds'))
    if expected:
        expected = [expected] if isinstance(expected, str) else expected
        line_kind = line.get('kind', 'feature')
        if line_kind not in expected and shape_class not in expected and 'any' not in expected:
            return False
    entry_shape = entry.get('stroke_type', entry.get('shape_class'))
    return not entry_shape or str(entry_shape).lower() in (shape_class, 'any', 'all')


def match_stroke(target_points, stroke_bank, top_k=10, seed=0, line=None):
    """Filter, register, geometrically rerank, then choose a bank exemplar.

    Entries can specify ``stroke_type``/``shape_class``, ``line_types``,
    ``designer``, pressure/opacity profiles and endpoint ``overshoot``. When
    no compatible typed candidate exists, untyped/general exemplars are used.
    """
    line = line or {}
    target_shape = _curve_class(target_points, line.get('geometry_type', line.get('curve_type')))
    candidates = []
    for index, entry in enumerate(stroke_bank or ()):
        if not isinstance(entry, dict) or 'points' not in entry:
            continue
        declared_shape = entry.get('stroke_type', entry.get('shape_class'))
        if not _metadata_matches(entry, line, target_shape):
            continue
        if (declared_shape and str(declared_shape).lower() not in
                (target_shape, 'any', 'all') and not entry.get('allow_shape_mismatch', False)):
            continue
        try:
            exemplar = (_affine_ellipse_registration(entry['points'], target_points)
                        if target_shape == 'ellipse' else entry['points'])
            registered, icp_error = _icp(exemplar, target_points)
        except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError):
            continue
        target_len = max(_length(target_points), 1e-9)
        hausdorff = _symmetric_hausdorff(registered, target_points) / target_len
        target_turn, stroke_turn = _turn_signature(target_points), _turn_signature(registered)
        curvature = (sum((a-b)**2 for a, b in zip(target_turn, stroke_turn)) /
                     max(len(target_turn), 1)) ** 0.5
        score = icp_error / target_len + 0.35 * hausdorff + 0.08 * curvature
        candidates.append((score, index, registered, entry, icp_error, hausdorff, curvature))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = random.Random(seed).choice(candidates[:max(1, top_k)])
    entry = chosen[3]
    return {'points': chosen[2], 'error': chosen[0], 'icp_error': chosen[4],
            'hausdorff_error': chosen[5], 'curvature_error': chosen[6],
            'source_index': chosen[1], 'designer': entry.get('designer'),
            'pressure': _profile(entry, 'pressure'),
            'opacity_profile': _profile(entry, 'opacity_profile', entry.get('opacity')),
            'overshoot': entry.get('overshoot', entry.get('overshoot_profile')),
            'style': entry.get('style', entry.get('stroke_type', target_shape))}


def load_stroke_bank(path):
    """Load a JSON bank of points and optional OpenSketch-derived metadata."""
    with open(path, 'r', encoding='utf-8') as stream:
        data = json.load(stream)
    strokes = data.get('strokes') if isinstance(data, dict) else data
    if not isinstance(strokes, list):
        raise ValueError('Stroke bank must be a list or an object with a strokes list')
    return strokes
