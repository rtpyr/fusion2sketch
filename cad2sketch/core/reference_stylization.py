"""Reference CAD2Sketch stroke matching, isolated from the fallback matcher.

This implements the released ``line_rendering.match_strokes`` choices and
transform families against a plain JSON bank. It intentionally preserves the
released ranking, top-k sampling, overshoot, perturbation, and constant
opacity behavior. It has no Fusion, NumPy, OpenCV, Shapely, or pyLowStroke
runtime dependency.

The input bank is produced locally from the original pickle files by
``tools/opensketch/convert_reference_bank.py``. Do not commit that bank or the
source assets: the original CAD2Sketch distribution is research-only.
"""

import math
import random


def _length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _resample(points, count=10):
    if len(points) < 2:
        return [tuple(points[0])] * count if points else []
    lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 1e-12:
        return [tuple(points[0]) for _ in range(count)]
    out = []
    for i in range(count):
        target = total * i / max(count - 1, 1)
        passed = 0.0
        for j, segment in enumerate(lengths):
            if target <= passed + segment or j == len(lengths) - 1:
                t = max(0.0, min(1.0, (target - passed) / max(segment, 1e-12)))
                a, b = points[j], points[j + 1]
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                break
            passed += segment
    return out


def _mean(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def _solve(matrix, rhs):
    """Small pivoted Gauss-Jordan solve used for the 8 homography unknowns."""
    rows = [list(row) + [value] for row, value in zip(matrix, rhs)]
    n = len(rows)
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) <= 1e-12:
            raise ValueError('degenerate stroke homography')
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v / scale for v in rows[col]]
        for r in range(n):
            if r == col:
                continue
            scale = rows[r][col]
            rows[r] = [a - scale * b for a, b in zip(rows[r], rows[col])]
    return [rows[i][-1] for i in range(n)]


def _homography(source, target):
    ata = [[0.0] * 8 for _ in range(8)]
    atb = [0.0] * 8
    for (x, y), (u, v) in zip(source, target):
        for row, value in (([x, y, 1, 0, 0, 0, -u * x, -u * y], u),
                           ([0, 0, 0, x, y, 1, -v * x, -v * y], v)):
            for i in range(8):
                atb[i] += row[i] * value
                for j in range(8):
                    ata[i][j] += row[i] * row[j]
    return _solve(ata, atb)


def _apply_homography(points, h):
    a, b, c, d, e, f, g, k = h
    out = []
    for x, y in points:
        z = g * x + k * y + 1.0
        if abs(z) <= 1e-12:
            raise ValueError('homography maps a stroke point to infinity')
        out.append(((a * x + b * y + c) / z, (d * x + e * y + f) / z))
    return out


def _rigid_fit(source, target):
    """Ordered, no-scale 2D Procrustes fit, matching the reference line path."""
    cs, ct = _mean(source), _mean(target)
    dot = cross = 0.0
    for (x, y), (u, v) in zip(source, target):
        x, y, u, v = x - cs[0], y - cs[1], u - ct[0], v - ct[1]
        dot += x * u + y * v
        cross += x * v - y * u
    angle = math.atan2(cross, dot)
    c, s = math.cos(angle), math.sin(angle)
    return [(ct[0] + c * (x - cs[0]) - s * (y - cs[1]),
             ct[1] + s * (x - cs[0]) + c * (y - cs[1])) for x, y in source]


def _covariance_axes(points):
    center = _mean(points)
    xx = sum((p[0] - center[0]) ** 2 for p in points) / len(points)
    yy = sum((p[1] - center[1]) ** 2 for p in points) / len(points)
    xy = sum((p[0] - center[0]) * (p[1] - center[1]) for p in points) / len(points)
    trace = xx + yy
    root = math.sqrt(max(0.0, ((xx - yy) * 0.5) ** 2 + xy * xy))
    values = (max(1e-12, trace * 0.5 + root), max(1e-12, trace * 0.5 - root))
    angle = 0.5 * math.atan2(2 * xy, xx - yy)
    return center, angle, (math.sqrt(values[0]), math.sqrt(values[1]))


def _register(target, exemplar, category):
    """Register a source exemplar with the released class-specific transform."""
    source_points = [tuple(p[:2]) for p in exemplar.get('points', ())]
    if len(source_points) < 2:
        return None
    source10, target10 = _resample(source_points, 10), _resample(target, 10)
    if category == 'line':
        target_mean = _mean(target)
        source_mean = _mean(source10)
        # ``Stroke.resample_rdp(epsilon=target_length/10)`` is applied to the
        # ten-point candidate in the original. Use the same tolerance here.
        simplified = _rdp(source10, _length(target) / 10.0)
        rdp_length = _length(simplified)
        if rdp_length <= 1e-12:
            return None
        scale = _length(target) / rdp_length
        scaled = [((x - source_mean[0]) * scale + target_mean[0],
                   (y - source_mean[1]) * scale + target_mean[1]) for x, y in source10]
        ratio = _length(scaled) / max(_length(target), 1e-12)
        if ratio < 0.9 or ratio > 1.1:
            return None
        fitted10 = _rigid_fit(scaled, target10)
        c0 = _mean(scaled)
        # Apply the same rigid transform from the sampled points to all source points.
        c1 = _mean(fitted10)
        angle = math.atan2(
            sum((a[0] - c0[0]) * (b[1] - c1[1]) - (a[1] - c0[1]) * (b[0] - c1[0])
                for a, b in zip(scaled, fitted10)),
            sum((a[0] - c0[0]) * (b[0] - c1[0]) + (a[1] - c0[1]) * (b[1] - c1[1])
                for a, b in zip(scaled, fitted10)))
        c, s = math.cos(angle), math.sin(angle)
        return [(c1[0] + c * ((x - source_mean[0]) * scale) - s * ((y - source_mean[1]) * scale),
                 c1[1] + s * ((x - source_mean[0]) * scale) + c * ((y - source_mean[1]) * scale))
                for x, y in source_points]
    if category == 'curve':
        try:
            return _apply_homography(source_points, _homography(source10, target10))
        except ValueError:
            return None
    # pyLowStroke's ellipse fitting is unavailable in the Fusion runtime. Use
    # the equivalent covariance whitening/recoloring map and disclose that
    # adapter approximation in benchmark metadata.
    source_center, source_angle, source_radii = _covariance_axes(source_points)
    target_center, target_angle, target_radii = _covariance_axes(target)
    cs, ss = math.cos(source_angle), math.sin(source_angle)
    ct, st = math.cos(target_angle), math.sin(target_angle)
    out = []
    for x, y in source_points:
        dx, dy = x - source_center[0], y - source_center[1]
        local_x, local_y = cs * dx + ss * dy, -ss * dx + cs * dy
        local_x *= target_radii[0] / source_radii[0]
        local_y *= target_radii[1] / source_radii[1]
        out.append((target_center[0] + ct * local_x - st * local_y,
                    target_center[1] + st * local_x + ct * local_y))
    return out


def _hausdorff(a, b):
    # Shapely's LineString Hausdorff compares continuous segments. Densify the
    # ordered polylines before using point-to-point distances as its pure-Python
    # approximation, so a two-point CAD line is not mistaken for two dots.
    a = _resample(a, max(64, len(a) * 4))
    b = _resample(b, max(64, len(b) * 4))
    def directed(x, y):
        return max(min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in y) for p in x)
    return max(directed(a, b), directed(b, a))


def _closed(points):
    return len(points) > 3 and math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1]) <= max(_length(points) * 0.08, 1.0)


def _category(points, hint=None):
    if hint in ('line', 'curve', 'ellipse'):
        return hint
    if _closed(points):
        return 'ellipse'
    chord = math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
    if chord <= 1e-9:
        return 'curve'
    deviation = max(abs((points[-1][0] - points[0][0]) * (points[0][1] - p[1]) -
                        (points[0][0] - p[0]) * (points[-1][1] - points[0][1])) / chord
                    for p in points[1:-1])
    return 'line' if deviation / chord <= 0.05 else 'curve'


def _profile_point(points, t):
    cumulative = [0.0]
    for a, b in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    if cumulative[-1] <= 1e-12:
        return tuple(points[0])
    distance = max(0.0, min(1.0, t)) * cumulative[-1]
    for i in range(len(points) - 1):
        if distance <= cumulative[i + 1] or i == len(points) - 2:
            u = (distance - cumulative[i]) / max(cumulative[i + 1] - cumulative[i], 1e-12)
            return (points[i][0] + u * (points[i + 1][0] - points[i][0]),
                    points[i][1] + u * (points[i + 1][1] - points[i][1]))
    return tuple(points[-1])


def _pressure_profile(points, profile, opacity):
    ts = [0.0]
    length = _length(points)
    if length > 1e-12:
        dist = 0.0
        for a, b in zip(points, points[1:]):
            dist += math.hypot(b[0] - a[0], b[1] - a[1])
            ts.append(dist / length)
    ts.extend(float(row[0]) for row in profile)
    ts = sorted(set(max(0.0, min(1.0, t)) for t in ts))
    expanded = [_profile_point(points, t) for t in ts]
    # The released implementation inserts the sampled opacity-profile points,
    # then overwrites every pressure value with one stroke-wide opacity.
    return expanded, [opacity] * len(expanded)


def _line_label(line, max_feature):
    feature_id = int(line.get('feature_id', line.get('sequence', 0)))
    if feature_id == max_feature and line.get('kind') == 'silhouette' and float(line.get('visibility', 1.0)) > 0.9:
        return 'silhouette_line'
    if feature_id == max_feature and line.get('kind') in ('feature', 'operation-profile'):
        return 'feature_line'
    return 'grid_lines'


def _sample_opacity(label, line, stylesheet, rng):
    types = stylesheet['opacities_per_type']
    if label == 'grid_lines':
        key = 'scaffold'
    elif label == 'silhouette_line':
        key = 'silhouette'
    else:
        key = 'vis_edges' if float(line.get('visibility', 1.0)) > 0.5 else 'occ_edges'
    values = types[key]
    return max(0.0, min(1.0, rng.gauss(float(values['mu']), float(values['sigma']) / 5.0)))


def _overshoot(points, ratio, rng, category):
    if category != 'line' or len(points) < 2:
        return list(points)
    dx, dy = points[1][0] - points[0][0], points[1][1] - points[0][1]
    length = math.hypot(dx, dy) or 1.0
    full = _length(points)
    start = rng.uniform(0.0, ratio * full)
    end = rng.uniform(0.0, ratio * full)
    a = (points[0][0] - dx / length * start, points[0][1] - dy / length * start)
    dx2, dy2 = points[-1][0] - points[-2][0], points[-1][1] - points[-2][1]
    length2 = math.hypot(dx2, dy2) or 1.0
    b = (points[-1][0] + dx2 / length2 * end, points[-1][1] + dy2 / length2 * end)
    return [a, b]


def _perturb(points, rng, category):
    if category != 'line' or len(points) < 2:
        return list(points)
    amount = _length(points) * 0.02
    result = list(points)
    result[0] = (result[0][0] + rng.uniform(-amount, amount), result[0][1] + rng.uniform(-amount, amount))
    result[-1] = (result[-1][0] + rng.uniform(-amount, amount), result[-1][1] + rng.uniform(-amount, amount))
    return result


def _normalize(values):
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return [0.0] * len(values)
    return [(v - low) / (high - low) for v in values]


def _rdp(points, epsilon):
    if len(points) <= 2:
        return list(points)
    a, b = points[0], points[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = math.hypot(dx, dy)
    distances = []
    for point in points[1:-1]:
        if denom <= 1e-12:
            distance = math.hypot(point[0] - a[0], point[1] - a[1])
        else:
            distance = abs(dx * (a[1] - point[1]) - (a[0] - point[0]) * dy) / denom
        distances.append(distance)
    if not distances or max(distances) <= epsilon:
        return [a, b]
    split = distances.index(max(distances)) + 1
    left, right = _rdp(points[:split + 1], epsilon), _rdp(points[split:], epsilon)
    return left[:-1] + right


def _smoothness(bank_entry):
    return float(bank_entry.get('smoothness', 10000.0))


def _straight_smoothness(points):
    """Mean point-to-fit-line distance divided by the fitted segment length."""
    if len(points) < 2:
        return 0.0
    center = _mean(points)
    xx = sum((p[0] - center[0]) ** 2 for p in points)
    yy = sum((p[1] - center[1]) ** 2 for p in points)
    xy = sum((p[0] - center[0]) * (p[1] - center[1]) for p in points)
    angle = 0.5 * math.atan2(2 * xy, xx - yy)
    ux, uy = math.cos(angle), math.sin(angle)
    projections = [(p[0] - center[0]) * ux + (p[1] - center[1]) * uy for p in points]
    span = max(projections) - min(projections)
    if span <= 1e-12:
        return 0.0
    residual = sum(abs(-(p[0] - center[0]) * uy + (p[1] - center[1]) * ux) for p in points)
    return residual / len(points) / span


def _profile_for(opacity, opacity_profiles):
    eligible = []
    for profile in opacity_profiles:
        pairs = profile.get('opacities', ())
        if len(pairs) > 1:
            eligible.append((abs(max(float(p[1]) for p in pairs) - opacity), pairs))
    return min(eligible, key=lambda x: x[0])[1] if eligible else [[0.0, opacity], [1.0, opacity]]


def _ellipse_multiplier(entry):
    return float(entry.get('opacity_multiplier', 1.0))


def stylize_reference(lines, bank, stylesheet, opacity_profiles, width=1000, height=1000, seed=0,
                      scale_factor=1.0, target_smoothness=0.3):
    """Reference-mode output; expects selected lines in normalized canvas space.

    ``bank`` is a list of entries with pixel ``points``, ``smoothness``,
    ``category`` (line/curve/ellipse), ``rdp_length`` and optional
    ``opacity_multiplier``. Returned points and profiles are pixel-space.
    """
    rng = random.Random(seed)
    result = []
    max_feature = max([int(l.get('feature_id', l.get('sequence', 0))) for l in lines] or [0])
    profiles = opacity_profiles or []
    opacity_types = stylesheet.get('opacities_per_type', {})
    if not all(k in opacity_types for k in ('scaffold', 'silhouette', 'vis_edges', 'occ_edges')):
        raise ValueError('reference stylesheet is missing released opacity categories')

    # Match the release's shared smoothness normalization, including its
    # high-valued sentinel for lines/ellipses and the optional length term.
    smoothness = [_straight_smoothness(item.get('points', ()))
                  if item.get('category') == 'line' else _smoothness(item) for item in bank]
    smooth_norm = _normalize(smoothness)
    smooth_distance = _normalize([abs(target_smoothness - v) for v in smooth_norm])
    lengths = [_length(item.get('points', ())) for item in bank]
    for index, line in enumerate(lines):
        if len(line.get('points', ())) < 2:
            continue
        target = [(float(p[0]) * width, float(p[1]) * height) for p in line['points']]
        category = _category(target, line.get('reference_class', line.get('geometry_type')))
        label = _line_label(line, max_feature)
        overshoot_id = {'silhouette_line': '0', 'feature_line': '1', 'grid_lines': '7'}[label]
        target = _overshoot(target, float(stylesheet.get('overshooting_per_type', {}).get(overshoot_id, 0.1)), rng, category)
        target = _perturb(target, rng, category)

        if category == 'ellipse':
            ids = [i for i, item in enumerate(bank) if item.get('category') == 'ellipse']
            cutoff = 5
        else:
            class_ids = [i for i, item in enumerate(bank) if item.get('category') == category]
            if not class_ids:
                class_ids = [i for i, item in enumerate(bank)
                             if item.get('category') == ('curve' if category == 'line' else 'line')]
            target_length = _length(target) / max(scale_factor, 1e-12)
            all_distances = [abs(target_length - value) for value in lengths]
            distance_norm = _normalize(all_distances)
            rank = sorted((0.5 * smooth_distance[i] + 0.5 * distance_norm[i], i)
                          for i in class_ids)
            nearest100 = [i for _, i in rank[:100]]
            if not nearest100:
                continue
            chosen30 = [rng.choice(nearest100) for _ in range(30)]
            # Preserve sampling with replacement; repeated ids are evaluated repeatedly.
            ids = chosen30
            cutoff = 10 if category == 'curve' else 15

        fitted = []
        for bank_id in ids:
            entry = bank[bank_id]
            if entry.get('category') != category:
                continue
            registered = _register(target, entry, category)
            if registered is None or len(registered) < 2:
                continue
            error = _hausdorff(registered, target)
            fitted.append((error, bank_id, registered, entry))
        fitted.sort(key=lambda item: item[0])
        if not fitted:
            # Keep the line visible if the original matcher would have skipped
            # it; the benchmark reports match coverage explicitly.
            continue
        start = 0 if category in ('curve', 'ellipse') else min(5, max(0, len(fitted) - 1))
        stop = min(len(fitted), cutoff)
        if category == 'ellipse':
            start = 0
        elif category == 'curve':
            start = 0
        pool = fitted[start:stop] or fitted[:1]
        error, bank_id, registered, entry = rng.choice(pool)
        opacity = _sample_opacity(label, line, stylesheet, rng)
        if category == 'ellipse':
            opacity = max(0.0, min(1.0, opacity * _ellipse_multiplier(entry)))
        profile = _profile_for(opacity, profiles)
        stroke_points, pressure = _pressure_profile(registered, profile, opacity)
        result.append({
            'id': len(result), 'points': [[x, y] for x, y in target],
            'stroke_points': [[x, y] for x, y in stroke_points],
            'width': 1.5 * scale_factor, 'opacity': 1.0,
            'pressure': pressure, 'opacity_profile': pressure,
            'kind': line.get('kind', 'feature'), 'line_type': label,
            'feature_id': line.get('feature_id', line.get('sequence', index)),
            'sequence': line.get('sequence', index), 'match_error': error,
            'stroke_source': bank_id, 'stroke_category': category,
            'style_pipeline': 'cad2sketch-reference',
        })
    return result
