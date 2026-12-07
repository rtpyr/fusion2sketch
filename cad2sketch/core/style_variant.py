"""Experimental stylization variant built on the released-code baseline.

Every option defaults to the reference behaviour (``reference_style``), so a
configuration that changes one key is a clean ablation of that change. The
reference module itself is never modified.

Options (``VariantConfig`` keys):

``smoothness``          'reference' | 'fixed'. 'fixed' drops the 10000
                        sentinel and normalises smoothness within each stroke
                        class, so ``target_smoothness`` actually acts.
``target_smoothness``   float, reference 0.3.
``opacity``             'reference' (constant per stroke) | 'bank_profile'
                        (the matched real stroke's own pressure profile,
                        rescaled to the sampled stroke opacity).
``label_gain``          per-label opacity multipliers (line hierarchy).
``curve_matching``      'reference' (projective homography) | 'similarity'
                        (rotation+uniform scale, no perspective warp).
``max_rel_hausdorff``   reject registered candidates whose Hausdorff distance
                        exceeds this fraction of the target length (None = off).
``overshoot_gain``      per-label multiplier of the stylesheet overshoot ratio.
``overshoot_curves``    extend open curves tangentially too.
``repeats``             per-label extra strokes drawn over the same line,
                        each a fresh match with ``repeat_opacity`` decay.
``seed`` / ``randomize`` fixed seed for comparisons, or system randomness.
"""

from math import hypot

from . import reference_style as ref

DEFAULTS = {
    'smoothness': 'reference',
    'target_smoothness': 0.3,
    'opacity': 'reference',
    'label_gain': {'grid_lines': 1.0, 'feature_line': 1.0, 'silhouette_line': 1.0},
    'curve_matching': 'reference',
    'max_rel_hausdorff': None,
    'overshoot_gain': {'grid_lines': 1.0, 'feature_line': 1.0, 'silhouette_line': 1.0},
    'overshoot_curves': False,
    'repeats': {'grid_lines': 0, 'feature_line': 0, 'silhouette_line': 0},
    'repeat_opacity': 0.75,
    'pool_size': 100,
    'draws': 30,
}

# First improved configuration, chosen from the ablation study in
# docs/research/2026-12-07-stylization-variant-evaluation.md.
CONCEPT_V1 = {
    'smoothness': 'fixed',
    'target_smoothness': 0.15,
    'opacity': 'bank_profile',
    'label_gain': {'grid_lines': 0.55, 'feature_line': 1.0, 'silhouette_line': 1.25},
    'curve_matching': 'similarity',
    'max_rel_hausdorff': 0.12,
    'overshoot_gain': {'grid_lines': 2.5, 'feature_line': 1.0, 'silhouette_line': 1.0},
    'overshoot_curves': True,
    'repeats': {'grid_lines': 0, 'feature_line': 1, 'silhouette_line': 2},
    'repeat_opacity': 0.7,
}


def config(**overrides):
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for key, value in overrides.items():
        if key not in DEFAULTS:
            raise KeyError('unknown variant option %r' % key)
        if isinstance(value, dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def fixed_smoothness_terms(bank, target):
    """Per-class normalised smoothness without the 10000 sentinel."""
    terms = [1.0] * len(bank.strokes)
    for ids, key in ((bank.straight_ids, 'smoothness_straight'), (bank.curved_ids, 'smoothness')):
        raw = []
        for i in ids:
            value = bank.strokes[i].get(key)
            raw.append(None if value is None or value >= ref.SMOOTHNESS_SENTINEL else float(value))
        known = sorted(v for v in raw if v is not None)
        if not known:
            continue
        lo, hi = known[0], known[int(0.98 * (len(known) - 1))]  # robust upper bound
        span = (hi - lo) or 1.0
        for i, value in zip(ids, raw):
            norm = 1.0 if value is None else min(1.0, (value - lo) / span)
            terms[i] = abs(target - norm)
    return terms


def match_similarity(target, bank_points):
    """Rotation + uniform scale registration on 10 arc-length samples."""
    other = [ref.eval_point(bank_points, t / 9.0) for t in range(10)]
    s_pts = [ref.eval_point(target, t / 9.0) for t in range(10)]
    om, sm = ref._mean(other), ref._mean(s_pts)
    rot, _ = ref.procrustes_2d(other, s_pts)
    num = den = 0.0
    for p, q in zip(other, s_pts):
        x, y = p[0] - om[0], p[1] - om[1]
        rx, ry = rot[0][0] * x + rot[0][1] * y, rot[1][0] * x + rot[1][1] * y
        num += rx * (q[0] - sm[0]) + ry * (q[1] - sm[1])
        den += x * x + y * y
    if den <= 0:
        return None
    scale = num / den
    if scale <= 0:
        return None
    out = []
    for p in bank_points:
        x, y = p[0] - om[0], p[1] - om[1]
        out.append((scale * (rot[0][0] * x + rot[0][1] * y) + sm[0],
                    scale * (rot[1][0] * x + rot[1][1] * y) + sm[1]))
    return out


def overshoot_curve(points, ratio, rng):
    """Tangential extension at both ends of an open curve."""
    if len(points) < 3:
        return list(points)
    length = ref.polyline_length(points)
    ext = []
    for a, b in ((points[0], points[min(2, len(points) - 1)]), (points[-1], points[max(-3, -len(points))])):
        vx, vy = a[0] - b[0], a[1] - b[1]
        n = hypot(vx, vy)
        d = rng.uniform(0.0, ratio * length)
        ext.append((a[0] + vx / n * d, a[1] + vy / n * d) if n > 0 else a)
    return [ext[0]] + list(points) + [ext[1]]


def _register(kind, target, stroke, cfg):
    if kind == 'straight':
        return ref.match_straight(target, stroke['points'])
    if kind == 'curve':
        if cfg['curve_matching'] == 'similarity':
            return match_similarity(target, stroke['points'])
        return ref.match_curve(target, stroke['points'])
    return ref.match_ellipse(target, stroke)


def _match_one(syn, bank, rng, cfg, smoothness, scale_factor, exclude=()):
    s_points = syn['points']
    s_len = ref.polyline_length(s_points)
    s_curved = ref.is_curved(s_points)
    s_ellipse = syn.get('is_ellipse', ref.is_ellipse_like(s_points))
    distance = ref._minmax([abs(s_len / scale_factor - length) for length in bank.lengths])
    similarity = [0.5 * a + 0.5 * b for a, b in zip(smoothness, distance)]
    pool_ids = bank.curved_ids if s_curved else bank.straight_ids
    if s_ellipse:
        close_ids = list(bank.ellipse_ids)
    else:
        order = ref._argsort(similarity, pool_ids)[:cfg['pool_size']]
        close_ids = [pool_ids[k] for k in rng.choices(order, cfg['draws'])] if order else []
    kind = 'ellipse' if s_ellipse else ('curve' if s_curved else 'straight')
    kept, dists, regs = [], [], []
    for other_id in close_ids:
        if other_id in exclude:
            continue
        if s_curved != bank.is_curved(other_id) or (not s_ellipse and bank.is_ellipse(other_id)):
            continue
        new = _register(kind, s_points, bank.strokes[other_id], cfg)
        if new is None:
            continue
        d = ref.hausdorff(new, s_points)
        if cfg['max_rel_hausdorff'] is not None and d > cfg['max_rel_hausdorff'] * max(s_len, 1e-9):
            continue
        kept.append(other_id)
        dists.append(d)
        regs.append(new)
    if not kept:
        return None
    ranked = sorted(range(len(dists)), key=lambda k: dists[k])[:5 if s_ellipse else 10]
    pick = rng.choice(ranked)
    return kept[pick], regs[pick], dists[pick], s_ellipse


def _opacity_profile(stroke, points, target, cfg, bank):
    if cfg['opacity'] == 'bank_profile':
        pressure = [float(p) for p in stroke.get('pressure', ())]
        if len(pressure) == len(points) and sum(pressure) > 0:
            mean = sum(pressure) / len(pressure)
            return list(points), [min(1.0, p * target / mean) for p in pressure]
    return ref._apply_opacity_profile(points, target, bank)


def stylize(edges, projected, bank, stylesheet, cfg=None, seed=0, randomize=False, display=1000):
    """Variant pipeline; same inputs and output shape as ``reference_style.stylize``."""
    cfg = cfg or config()
    rng = ref.StyleRng(seed, randomize)
    labels = ref.style_labels(edges)
    opacities = [ref.sample_opacity(label, edge, stylesheet, rng) for label, edge in zip(labels, edges)]
    if cfg['smoothness'] == 'fixed':
        smoothness = fixed_smoothness_terms(bank, cfg['target_smoothness'])
    else:
        smoothness = ref.reference_smoothness_terms(bank, cfg['target_smoothness'])
    scale_factor = min(972.0, float(display)) / 972.0
    strokes = []
    for index, (label, points, opacity) in enumerate(zip(labels, projected, opacities)):
        base = [tuple(p[:2]) for p in points]
        ratio = ref.overshoot_ratio(label, stylesheet) * cfg['overshoot_gain'].get(label, 1.0)
        target = min(1.0, opacity * cfg['label_gain'].get(label, 1.0))
        used = set()
        for repeat in range(1 + int(cfg['repeats'].get(label, 0))):
            if ref.is_curved(base):
                syn_points = overshoot_curve(base, ratio, rng) if (
                    cfg['overshoot_curves'] and not ref.is_ellipse_like(base)) else list(base)
            else:
                syn_points = ref.perturb_stroke(ref.overshoot_stroke(base, ratio, rng), rng)
            syn = {'points': syn_points}
            match = _match_one(syn, bank, rng, cfg, smoothness, scale_factor, exclude=used)
            if match is None:
                continue
            other_id, registered, dist, is_ellipse = match
            used.add(other_id)
            stroke = bank.strokes[other_id]
            level = target * (cfg['repeat_opacity'] ** repeat)
            if is_ellipse:
                level *= stroke.get('opacity_multiplier') or 1.0
            coords, pressure = _opacity_profile(stroke, registered, level, cfg, bank)
            strokes.append({'points': coords, 'pressure': pressure, 'source_index': other_id,
                            'synthetic_index': index, 'hausdorff': dist, 'label': label,
                            'repeat': repeat, 'synthetic_points': syn_points})
    return {'strokes': strokes, 'labels': labels, 'seed': rng.seed, 'config': cfg,
            'scale_factor': scale_factor}
