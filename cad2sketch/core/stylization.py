"""OpenSketch-compatible stroke matching interfaces and pure-Python ICP."""

import json
import random
from math import atan2, cos, hypot, sin, sqrt


def resample_polyline(points, count=32):
    if len(points) < 2:
        return list(points)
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
    angle_total, scale_total = 0.0, scale0
    for _ in range(max_iterations):
        pairs = [min(dst, key=lambda q: (p[0]-q[0])**2 + (p[1]-q[1])**2) for p in src]
        cs, cp = _center(src), _center(pairs)
        ax = ay = bx = by = denominator = 0.0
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
        angle_total += angle
        scale_total *= scale
        error = sum(min((p[0]-q[0])**2 + (p[1]-q[1])**2 for q in dst) for p in src) / len(src)
        if previous_error is not None and abs(previous_error-error) <= tolerance:
            break
        previous_error = error
    registered = [(x+ct[0], y+ct[1]) for x, y in src]
    return registered, sqrt(previous_error or 0.0)


def match_stroke(target_points, stroke_bank, top_k=10, seed=0):
    """ICP-register each library stroke, then choose deterministically among k best.

    Bank entries are dictionaries containing `points` and optional `pressure`
    and `opacity_profile` arrays. This function accepts user-supplied data; it
    does not bundle or redistribute OpenSketch assets.
    """
    matches = []
    for index, entry in enumerate(stroke_bank or ()):
        try:
            registered, error = _icp(entry['points'], target_points)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        matches.append((error, index, registered, entry))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]))
    chosen = random.Random(seed).choice(matches[:max(1, top_k)])
    opacity = chosen[3].get('opacity_profile')
    if isinstance(opacity, dict):
        opacity = opacity.get('opacities')
    return {'points': chosen[2], 'error': chosen[0], 'source_index': chosen[1],
            'pressure': chosen[3].get('pressure'),
            'opacity_profile': opacity}


def load_stroke_bank(path):
    """Load a JSON bank of normalized stroke point arrays and style profiles."""
    with open(path, 'r', encoding='utf-8') as stream:
        data = json.load(stream)
    strokes = data.get('strokes') if isinstance(data, dict) else data
    if not isinstance(strokes, list):
        raise ValueError('Stroke bank must be a list or an object with a strokes list')
    return strokes
