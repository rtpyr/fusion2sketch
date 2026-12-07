"""Host-independent projection, line selection, and stroke stylization."""

from math import cos, radians, sin, sqrt


def camera_basis(theta_degrees, phi_degrees):
    theta, phi = radians(theta_degrees), radians(phi_degrees)
    direction = (sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta))
    right = (-sin(phi), cos(phi), 0.0)
    up = (direction[1] * right[2] - direction[2] * right[1],
          direction[2] * right[0] - direction[0] * right[2],
          direction[0] * right[1] - direction[1] * right[0])
    return direction, right, up


def project_point(point, center, basis, camera_distance):
    direction, right, up = basis
    delta = tuple(point[i] - center[i] for i in range(3))
    depth = max(camera_distance - sum(delta[i] * direction[i] for i in range(3)), camera_distance * 0.05)
    return (sum(delta[i] * right[i] for i in range(3)) / depth,
            sum(delta[i] * up[i] for i in range(3)) / depth,
            depth)


def project_lines(lines, center, theta=60.0, phi=125.0, radius=1.4, padding=0.08):
    basis = camera_basis(theta, phi)
    source_points = [point for line in lines for point in line['points']]
    if not source_points:
        return []
    diagonal = sqrt(sum((max(p[i] for p in source_points) - min(p[i] for p in source_points)) ** 2
                        for i in range(3)))
    camera_distance = max(diagonal * radius, 1e-9)
    projected = []
    for line in lines:
        samples = [project_point(point, center, basis, camera_distance) for point in line['points']]
        if len(samples) > 1:
            projected.append(dict(line, points=[(p[0], p[1]) for p in samples],
                                  depths=[p[2] for p in samples]))
    if not projected:
        return []
    xs = [p[0] for line in projected for p in line['points']]
    ys = [p[1] for line in projected for p in line['points']]
    width, height = max(max(xs) - min(xs), 1e-9), max(max(ys) - min(ys), 1e-9)
    scale = min(1.0 / width, 1.0 / height) * (1.0 - 2.0 * padding)
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    for line in projected:
        line['points'] = [((x - cx) * scale + 0.5, 0.5 - (y - cy) * scale)
                          for x, y in line['points']]
    return projected


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _segment_intersection(a, b, c, d, tolerance=1e-7):
    r, s = (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1])
    denom = _cross(r, s)
    if abs(denom) <= tolerance:
        return None
    ca = (c[0] - a[0], c[1] - a[1])
    t, u = _cross(ca, s) / denom, _cross(ca, r) / denom
    if -tolerance <= t <= 1 + tolerance and -tolerance <= u <= 1 + tolerance:
        return (a[0] + t * r[0], a[1] + t * r[1], t, u)
    return None


def _segments(line):
    points = line.get('points', ())
    return list(zip(points, points[1:]))


def _line_intersections(first, second, tolerance):
    hits = []
    for i, (a, b) in enumerate(_segments(first)):
        for j, (c, d) in enumerate(_segments(second)):
            hit = _segment_intersection(a, b, c, d, tolerance)
            if hit:
                hits.append((i, j, hit))
    return hits


def _point_line_distance(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return sqrt((point[0] - a[0]) ** 2 + (point[1] - a[1]) ** 2)
    t = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2))
    return sqrt((point[0] - a[0] - t * dx) ** 2 + (point[1] - a[1] - t * dy) ** 2)


def _overlap_ratio(first, second, tolerance):
    a_segments, b_segments = _segments(first), _segments(second)
    if not a_segments or not b_segments:
        return 0.0
    overlap = 0
    for a, b in a_segments:
        mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
        if min(_point_line_distance(mid, c, d) for c, d in b_segments) <= tolerance:
            overlap += 1
    return overlap / float(len(a_segments))


def select_lines(lines, clutter_weight=0.1, keep_all=False, construction_weight=0.5,
                 intersection_tolerance=0.0025, solver='heuristic'):
    """Select strokes with the paper's visibility, anchoring, and clutter terms.

    The exact reference is a mixed integer program solved with Gurobi. This
    dependency-free implementation approximates its same classes of terms
    with deterministic marginal-gain selection.
    """
    if keep_all:
        return list(lines)
    if solver not in ('heuristic', 'gurobi', 'auto'):
        raise ValueError("solver must be 'heuristic', 'gurobi', or 'auto'")
    count = len(lines)
    if solver in ('gurobi', 'auto'):
        from .gurobi_selector import select_lines_gurobi
        try:
            return select_lines_gurobi(lines, lambda_1=construction_weight,
                                       lambda_2=clutter_weight,
                                       intersection_tolerance=intersection_tolerance)
        except ImportError:
            if solver == 'gurobi':
                raise
    if count < 2:
        return list(lines)
    weight_clutter = max(0.0, min(1.0, clutter_weight))
    weight_construction = max(0.0, construction_weight)
    order = sorted(range(count), key=lambda i: (lines[i].get('sequence', i), i))
    preceding = [set() for _ in lines]
    hits = {}
    for oi, i in enumerate(order):
        for j in order[:oi]:
            pair_hits = _line_intersections(lines[j], lines[i], intersection_tolerance)
            if pair_hits:
                preceding[i].add(j)
                hits[(j, i)] = pair_hits

    dependencies = [0] * count
    for i in range(count):
        dependencies[i] = sum(1 for k in range(i + 1, count) if i in preceding[k])
    base = []
    for i, line in enumerate(lines):
        kind = line.get('kind', 'feature')
        visibility = max(0.0, min(1.0, line.get('visibility', 1.0)))
        if kind in ('feature', 'silhouette'):
            value = 1.0 + 0.5 * visibility + max(0.0, line.get('priority', 0.0))
        else:
            value = weight_construction * (0.25 + 0.35 * visibility + max(0.0, line.get('priority', 0.0)))
        base.append(value)

    selected = set()
    # Build a coherent construction history. A line is rewarded for crossings
    # at its endpoints and for high-valence crossings with already selected lines.
    while True:
        best, best_gain = None, 1e-9
        for i, line in enumerate(lines):
            if i in selected:
                continue
            support = 0.0
            intersection_points = []
            for j in preceding[i] & selected:
                for _, _, h in hits[(j, i)]:
                    intersection_points.append((h[0], h[1]))
            if intersection_points:
                support = 0.18 + min(0.45, 0.09 * len(intersection_points))
                points = line.get('points', ())
                if points and any((p[0] - points[0][0]) ** 2 + (p[1] - points[0][1]) ** 2 < 0.015 ** 2
                                       for p in intersection_points):
                    support += 0.12
                if points and any((p[0] - points[-1][0]) ** 2 + (p[1] - points[-1][1]) ** 2 < 0.015 ** 2
                                       for p in intersection_points):
                    support += 0.12
            elif line.get('kind') not in ('feature', 'silhouette'):
                support -= 0.18
            dependency = 1.0 + min(1.0, dependencies[i] * 0.04)
            overlap = sum(_overlap_ratio(line, lines[j], 0.004) for j in selected)
            crossing_clutter = sum(len(_line_intersections(line, lines[j], intersection_tolerance))
                                   for j in selected)
            gain = base[i] + support * dependency - weight_clutter * (0.55 * overlap + 0.08 * crossing_clutter)
            if gain > best_gain:
                best, best_gain = i, gain
        if best is None:
            break
        selected.add(best)

    return [line for i, line in enumerate(lines) if i in selected]


def _sample_profile(profile, t, default):
    if not profile:
        return default
    if isinstance(profile, (int, float)):
        return float(profile)
    if isinstance(profile, dict):
        profile = profile.get('opacities', profile.get('profile', []))
        if not profile:
            return default
    if profile and not isinstance(profile[0], (list, tuple)):
        position = t * (len(profile) - 1)
        index = int(position)
        alpha = position - index
        if index >= len(profile) - 1:
            return float(profile[-1])
        return float(profile[index]) * (1-alpha) + float(profile[index+1]) * alpha
    points = sorted(profile)
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t0 <= t <= t1:
            alpha = (t - t0) / max(t1 - t0, 1e-12)
            return v0 + alpha * (v1 - v0)
    return default


def to_palette_payload(lines, width=1024, height=1024, roughness=0.6, stroke_profiles=None,
                       stroke_bank=None, stroke_seed=0):
    from .stylization import match_stroke
    result = []
    for index, line in enumerate(lines):
        kind = line.get('kind', 'feature')
        construction = kind not in ('feature', 'silhouette')
        profile = (stroke_profiles or {}).get(kind, {})
        points = line['points']
        pixel_points = [(round(x * width, 2), round(y * height, 2)) for x, y in points]
        matched = match_stroke(pixel_points, stroke_bank, seed=stroke_seed + index) if stroke_bank else None
        width_profile = matched.get('pressure') if matched else profile.get('width_profile')
        opacity_profile = matched.get('opacity_profile') if matched else profile.get('opacity_profile')
        profile_count = len(matched['points']) if matched else len(points)
        # Keep per-point pressure/opacity profiles for renderers that support
        # variable strokes while preserving compatibility with the simple canvas.
        result.append({
            'id': index,
            'points': [[x, y] for x, y in pixel_points],
            'stroke_points': matched['points'] if matched else None,
            'width': profile.get('width', (1.0 if construction else 1.8) * (1.0 + roughness * 0.12)),
            'opacity': profile.get('opacity', (0.28 if construction else 0.9) * line.get('visibility', 1.0)),
            'pressure': [_sample_profile(width_profile, i / max(profile_count - 1, 1), 1.0)
                         for i in range(profile_count)],
            'opacity_profile': [_sample_profile(opacity_profile, i / max(profile_count - 1, 1), 1.0)
                                for i in range(profile_count)],
            'kind': kind,
        })
    return {'width': width, 'height': height, 'roughness': roughness, 'lines': result}
